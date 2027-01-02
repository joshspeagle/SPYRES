// SPDX-License-Identifier: GPL-3.0-or-later
//! Convective mixing as a split operator: implicit diffusion of every
//! species with the mixing-length diffusion coefficient.
//!
//! In mass coordinates `dX/dt = d/dm (sigma dX/dm)` with
//! `sigma = (4 pi r^2 rho)^2 D` at each face. Backward Euler on the
//! staggered mesh gives, for cell `k`,
//!
//! `dm_k (X_k - X_k^n) / dt = a_k (X_{k-1} - X_k) - a_{k+1} (X_k - X_{k+1})`,
//! `a_k = sigma_k / dm_bar_k`, `dm_bar_k = (dm_{k-1} + dm_k) / 2`,
//!
//! a tridiagonal M-matrix shared by all species. The scheme conserves the
//! mass of every species (the fluxes telescope), keeps mass fractions in
//! `[0, 1]` and their sum at one by construction, and needs no clipping.
//! `D = max(D_MLT, D_min)`: `D_MLT` from the Henyey mixing-length theory
//! ([`crate::mlt::mlt`]) at each interior face (zero where radiative) and
//! an optional floor `D_min` (cm^2 s^-1). MESA applies `min_D_mix = 1d3`
//! only when `set_min_D_mix` is true, which is not its default
//! (`star/defaults/controls.defaults`), so the default floor is zero: a
//! floor of `1e3` on MESA's fine mesh at the core edge exchanges about 10%
//! of a cell per step. The coefficients are computed from the state the operator
//! receives and its microphysics (`Derived`).

use spyres_next_engine::assembly::RowContributor;
use spyres_next_engine::budget::{ErrorSource, EstimatorTerm};
use spyres_next_engine::error::{EngineError, MicroError, SolveError};
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{Derived, State};
use spyres_next_engine::transport::{
    CarryFn, Corrector, Transport, TransportMode,
};
use spyres_next_engine::Component;
use spyres_next_num::{CostCounters, MathPolicy, Real, WorkEvent};

use crate::consts::FOUR_PI;
use crate::conv_speed::{failure, steps_from, SharedStart};
use crate::glitches::{Glitches, MinDMix};
pub use crate::ledoux_term::{composition_term, LedouxTerm};
pub use crate::mixstages::mix_table;
use crate::mlt::{
    Convection, Criterion, FaceOut, MixClass, MltOption, ThermoFace,
    ThermohalineOption,
};
use crate::overshoot::{Overshoot, OvershootSet};
use crate::physics::{
    face_inputs_of, face_masses, face_mixing_thermo, Cell, CellData,
};
use crate::sig_limit::{locate_mixing_boundaries, MixBdy, SigCells, SigLimit};
use crate::tdc::{TdcError, TdcStep};
use spyres_next_num::Plain;
use std::sync::{Arc, Mutex};

/// Default floor of the mixing coefficient (cm^2 s^-1): none, as MESA's
/// default `set_min_D_mix = .false.`.
pub const MIN_D_MIX: f64 = 0.0;

/// Faces per pool task of [`face_profile`].
pub(crate) const FACE_CHUNK: usize = 64;

/// Convection at every face of `state` (entry 0, the surface, is unused),
/// with the face density. Each face is computed on its own, on the pool
/// when it has more than one thread, so the result is the same for any
/// thread count.
#[must_use]
pub fn face_profile<P: MathPolicy>(
    state: &State,
    derived: &Derived,
    conv: Convection,
) -> Vec<(f64, FaceOut<Plain<P>>)> {
    face_profile_with::<P>(state, derived, conv, &[])
        .into_iter()
        .map(|(rho, f, _)| (rho, f))
        .collect()
}

/// One face of [`face_profile_with`]: face density (g cm^-3), convection
/// and mixing class.
pub type FaceMix<P> = (f64, FaceOut<Plain<P>>, MixClass);

/// [`face_profile`] with the Ledoux composition term `glc` held per face
/// (`nz` entries; empty: zero everywhere) and each face's mixing class.
///
/// # Panics
///
/// If a face fails, which only the TDC kernel can do; no face has a TDC
/// context here (under [`MltOption::Tdc`] every face takes `'Cox'`).
#[must_use]
pub fn face_profile_with<P: MathPolicy>(
    state: &State,
    derived: &Derived,
    conv: Convection,
    glc: &[f64],
) -> Vec<FaceMix<P>> {
    face_profile_steps::<P>(state, derived, conv, glc, Vec::new(), &[])
        .expect("no face has a TDC context here, and only TDC fails")
}

/// [`face_profile_with`] with each face's time-dependent convection
/// context (`steps[k]` for face `k`; empty: none), as the mixing forms it
/// under [`MltOption::Tdc`] ([`crate::conv_speed::steps_of`]), and the
/// factor `gradr[k]` on the radiative gradient at face `k` (empty: `1`,
/// no rotation; [`crate::rotation::gradr_factors`]).
///
/// # Errors
///
/// A TDC failure at a face, as a recoverable solve failure
/// ([`crate::conv_speed::failure`]).
pub fn face_profile_steps<P: MathPolicy>(
    state: &State,
    derived: &Derived,
    conv: Convection,
    glc: &[f64],
    steps: Vec<Option<TdcStep>>,
    gradr: &[f64],
) -> Result<Vec<FaceMix<P>>, EngineError> {
    face_profile_masked::<P>(state, derived, conv, glc, steps, gradr, &[], &[])
}

/// [`face_profile_steps`] with MESA's no-mixing rules of the crystal core
/// and of phase separation's mixed region: a face whose `mask` entry is
/// nonzero (MESA's mixing type code, [`mask_class`]) takes `no_mixing`
/// with `gradT = gradr` before the mixing-length theory
/// (`set_no_mixing`, `turb_info.f90:143-159, 291-332`). An empty `mask`
/// masks nothing. `thermo[k]` is face `k`'s composition for thermohaline
/// mixing other than `'Kippenhahn'` ([`crate::mlt::thermo_faces`]; empty:
/// none).
///
/// # Errors
///
/// As [`face_profile_steps`].
#[allow(clippy::too_many_arguments)]
pub fn face_profile_masked<P: MathPolicy>(
    state: &State,
    derived: &Derived,
    conv: Convection,
    glc: &[f64],
    steps: Vec<Option<TdcStep>>,
    gradr: &[f64],
    mask: &[i8],
    thermo: &[ThermoFace],
) -> Result<Vec<FaceMix<P>>, EngineError> {
    face_profile_cgrav::<P>(
        state,
        derived,
        conv,
        glc,
        steps,
        (gradr, mask, thermo, &[]),
    )
}

/// [`face_profile_masked`] with the gravitational constant `cgrav[k]` at
/// face `k` (empty: [`crate::consts::G`]; MESA's `cgrav(k)`,
/// [`crate::cgrav`]).
///
/// # Errors
///
/// As [`face_profile_steps`].
#[allow(clippy::too_many_arguments)]
pub fn face_profile_cgrav<P: MathPolicy>(
    state: &State,
    derived: &Derived,
    conv: Convection,
    glc: &[f64],
    steps: Vec<Option<TdcStep>>,
    (gradr, mask, thermo, cgrav): (&[f64], &[i8], &[ThermoFace], &[f64]),
) -> Result<Vec<FaceMix<P>>, EngineError> {
    let nz = state.n_zones();
    let cells = CellData {
        trial: state,
        derived,
        net: None,
        eps_neu_start: None,
    };
    let inputs = FaceInputs {
        cells: (0..nz).map(|k| cells.plain::<P>(k)).collect(),
        dm: state.dm.clone(),
        // MESA's `m`, `M_center` included (`#2225` G18).
        m: crate::rotation::enclosed_masses(state),
        ln_rho: state.ln_rho.clone(),
        conv,
        glc: glc.to_vec(),
        tdc: steps,
        gradr: gradr.to_vec(),
        mask: mask.to_vec(),
        thermo: thermo.to_vec(),
        cgrav: cgrav.to_vec(),
    };
    let pool = spyres_next_micro::pool::global();
    let faces: Vec<_> = if pool.threads() < 2 || nz <= FACE_CHUNK {
        (0..nz).map(|k| inputs.face(k)).collect()
    } else {
        let inputs = std::sync::Arc::new(inputs);
        spyres_next_micro::pool::map_chunks(
            pool,
            nz.div_ceil(FACE_CHUNK),
            move |c| {
                (c * FACE_CHUNK..((c + 1) * FACE_CHUNK).min(nz))
                    .map(|k| inputs.face(k))
                    .collect::<Vec<_>>()
            },
        )
        .into_iter()
        .flatten()
        .collect()
    };
    faces
        .into_iter()
        .enumerate()
        .map(|(k, f)| f.map_err(|e| EngineError::Solve(failure(e, k))))
        .collect()
}

/// Owned inputs of [`face_profile`], so pool tasks can hold them.
struct FaceInputs<P: MathPolicy> {
    cells: Vec<Cell<Plain<P>>>,
    dm: Vec<f64>,
    m: Vec<f64>,
    ln_rho: Vec<f64>,
    conv: Convection,
    glc: Vec<f64>,
    tdc: Vec<Option<TdcStep>>,
    gradr: Vec<f64>,
    mask: Vec<i8>,
    thermo: Vec<ThermoFace>,
    cgrav: Vec<f64>,
}

/// The mixing class of MESA's mixing type code `code` in a no-mixing mask
/// ([`face_profile_masked`]): `-2` hydro velocity cut (`set_no_mixing`,
/// `turb_info.f90:181-208`), `-1` `crystallized`, `10`
/// `phase_separation_mixing`, `None` for `0` (not masked).
///
/// # Panics
///
/// On any other code.
#[must_use]
pub fn mask_class(code: i8) -> Option<MixClass> {
    match code {
        0 => None,
        -2 => Some(MixClass::None),
        -1 => Some(MixClass::Crystallized),
        10 => Some(MixClass::PhaseSeparation),
        c => panic!("no-mixing mask code {c} is not -2, -1, 0 or 10"),
    }
}

impl<P: MathPolicy> FaceInputs<P> {
    /// Face density, convection and class at face `k` (face 1 stands in
    /// for 0).
    fn face(&self, k: usize) -> Result<FaceMix<P>, TdcError> {
        let nz = self.dm.len();
        let kk = k.max(1).min(nz - 1);
        let glc = self.glc.get(kk).copied().unwrap_or(0.0);
        let masked = mask_class(self.mask.get(kk).copied().unwrap_or(0));
        let (_, f, class) = if let Some(c) = masked {
            let face = face_inputs_of(
                &self.cells[kk - 1],
                &self.cells[kk],
                self.dm[kk - 1],
                self.dm[kk],
                self.m[kk],
            )
            .with_gradr_factor(self.gradr.get(kk).copied().unwrap_or(1.0))
            .with_cgrav(crate::cgrav::at(&self.cgrav, kk));
            (face.p, crate::mlt::no_mixing(&face).0, c)
        } else {
            face_mixing_thermo(
                &self.cells[kk - 1],
                &self.cells[kk],
                self.dm[kk - 1],
                self.dm[kk],
                self.m[kk],
                self.conv,
                glc,
                self.tdc.get(kk).copied().flatten().as_ref(),
                self.gradr.get(kk).copied().unwrap_or(1.0),
                self.thermo.get(kk).copied(),
                crate::cgrav::at(&self.cgrav, kk),
            )?
        };
        let (wo, wi) = (
            self.dm[kk] / (self.dm[kk - 1] + self.dm[kk]),
            self.dm[kk - 1] / (self.dm[kk - 1] + self.dm[kk]),
        );
        let rho =
            wo * P::exp(self.ln_rho[kk - 1]) + wi * P::exp(self.ln_rho[kk]);
        Ok((rho, f, class))
    }
}

/// Lab diagnostic (`#2222`): per face `[grad_rad, grad_t, d_mix, a]` of
/// the last call and, when the mixing table is on, its `[mixing_type,
/// D_mix, grada_face, gradL]` (`NaN` without the table; entry 0, the
/// surface, unused).
/// Two logs are equal when they share the same table.
#[derive(Debug, Clone, Default)]
pub struct FaceLog(pub Arc<Mutex<Vec<[f64; 8]>>>);

impl PartialEq for FaceLog {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Shared step-start `(u_start, cs_start)` published by
/// [`crate::physics::StarStructure::prepare`] after remesh and before the
/// first mixing pass of each step (`turb_info.f90:181-208`).
pub type SharedUStart = Arc<Mutex<Option<(Vec<f64>, Vec<f64>)>>>;

/// The convective-mixing transport component.
#[derive(Debug, Clone)]
pub struct ConvectiveMixing {
    /// Burns together with the mixing when set ([`crate::compose`]).
    pub composer: Option<crate::compose::Composer>,
    /// Burn error measure of the last coupled step.
    last_burn: f64,
    /// Mixing-length parameter (dimensionless).
    pub conv: Convection,
    /// Prototype: the core's edge as an unknown of the step
    /// ([`crate::edge`]).
    pub edge: Option<crate::edge::EdgeMem>,
    /// Why [`Self::edge`] cannot follow a hydrogen core here; the first one
    /// that appears is an error ([`crate::recipe::StarConfig::core_edge_guard`]).
    pub edge_guard: Option<String>,
    /// Whether the edge acts in the try from `(age, dt)`: decided in its
    /// first pass and kept.
    edge_acts: Option<(f64, f64, bool)>,
    /// With [`crate::compose::Composer::bdf2_core_h`], whether the try from
    /// `(age, dt)` started with hydrogen in the centre: decided in its first
    /// pass and kept.
    core_h: Option<(f64, f64, bool)>,
    /// With [`Self::edge`], whether the latest try had it: `edge` or `no
    /// hydrogen core`.
    pub edge_record: Option<crate::compose::SharedScheme>,
    /// Remove mixing singletons as MESA does by default (lab probe,
    /// `#2222`; `mix_info.f90:999-1076`): a single mixed face between
    /// unmixed ones is unmixed, a single unmixed face between mixed ones
    /// takes the mean of their `cdc = (4 pi r^2 rho)^2 D`.
    pub remove_singletons: bool,
    /// Which faces mixed in the last step (`a > 0`), for the remesher's
    /// merge block and composition floor (lab, `#2222`).
    pub mixed_faces: Option<Arc<Mutex<Vec<bool>>>>,
    /// The faces as MESA's mesh planner reads them, `[convective,
    /// gradr > grada]` per face (`nz`, face 0 the surface), written each
    /// step for [`crate::remesh::StarMesh::mesa_faces`] (lab, `#2225`):
    /// MESA's `mixing_type == convective_mixing` after singleton removal
    /// and `gradr(k) > grada(k)` with the cell's `grada`
    /// (`mesh_plan.f90:643-649, 785-797`).
    pub mesa_faces: Option<Arc<Mutex<Vec<[bool; 2]>>>>,
    /// Optional per-face `[gradr, grada]` snapshot for
    /// `StarHooks::other_mesh_functions` (`nz`, surface first).
    pub mesh_grads: Option<Arc<Mutex<Vec<[f64; 2]>>>>,
    /// Optional shared per-face mixing classes read by `other_mesh_delta_coeff_factor`.
    pub mesh_mix_classes: Option<Arc<Mutex<Vec<MixClass>>>>,
    /// The convective boundaries of the step's mixing, located after
    /// predictive mixing and before overshooting as MESA does
    /// (`mix_info.f90:163-170`), with the step's length, for the
    /// remesher's `convective_bdy` mesh function (`#2225`,
    /// [`crate::remesh::MeshControls::conv_bdy`]).
    pub conv_bdys: Option<crate::remesh::SharedBoundaries>,
    /// The face coefficients `a` (g s^-1, `nz + 1`, surface first) that
    /// the step mixed with, after singleton removal and the
    /// `sig_term_limit` cap: MESA's `sig` (`get_convection_sigmas`,
    /// `star/private/mix_info.f90:1406-1445`), which `check_dX_nuc_drop`
    /// reads for the inflow (`star/private/timestep.f90:2201-2222`).
    pub face_sig: Option<Arc<Mutex<Vec<f64>>>>,
    /// MESA's `D_mix` at each face (cm^2 s^-1; entry 0, the surface,
    /// zero) of the try's first pass, after the mixing table's stages and
    /// before the `sig_term_limit` cap, for the timestep limits (MESA's
    /// `check_dX` reads `s% D_mix`, `star/private/timestep.f90:532-548`).
    /// With `keep_first_pass_d`, later passes of a try leave it as the
    /// first pass wrote it.
    pub face_d: Option<Arc<Mutex<Vec<f64>>>>,
    /// The faces (`nz`) the `min_D_mix` floor alone mixed in the same pass
    /// (all false where the floor was not applied), written with
    /// [`Self::face_d`].
    pub face_floor_only: Option<Arc<Mutex<Vec<bool>>>>,
    /// Later passes of a try (same age and step) use the face coefficients
    /// of the first pass, as MESA keeps the start-of-step `D` through its
    /// coupled solve (`#2222`; on by default with the corrector, `#2225`).
    pub keep_first_pass_d: bool,
    /// MESA's `sig_term_limit` (default `1e13`, `mix_info.f90:1433-1445`):
    /// each face coefficient is capped at
    /// `sig_term_limit * min(dm_k, dm_{k-1}) / dt`, which keeps the mixing
    /// terms `dt a / dm` of the composition solve below `sig_term_limit`.
    pub sig_term_limit: f64,
    /// MESA's second limit on the coefficients above a central
    /// temperature of `2.8e9` K ([`crate::sig_limit`]).
    pub sig_limit: SigLimit,
    /// The structure's start of the step under [`MltOption::Tdc`]
    /// ([`SharedStart`]): the mixing evaluates each face with the same
    /// start speed and residual scale as the structure's rows.
    pub tdc_start: Option<SharedStart>,
    /// The case's `other_alpha_mlt` ([`crate::alpha_mlt`], `#2225`), read
    /// by the stages of the mixing table and not by the mixing-length
    /// theory; `None`: the scalar alpha.
    pub alpha_slot: Option<crate::alpha_mlt::AlphaSlot>,
    /// Optional custom overshoot callback (`other_overshooting_scheme`).
    pub other_overshoot: Option<crate::hooks::OtherOvershootSlot>,
    /// Optional per-face `adjust_mlt_gradT_fraction` slot shared with
    /// structure rows (`other_adjust_mlt_gradT_fraction`).
    pub gradt_fraction_slot: Option<crate::hooks::OtherGradTFractionSlot>,
    /// Optional RTI controls published by [`crate::physics::StarStructure`].
    pub rti_ctl: Option<crate::rti::RtiControls>,
    /// Shared per-face `eta_RTI` (`cm^2 s^-1`) published by
    /// [`crate::physics::StarStructure`].
    pub rti_eta_slot: Option<Arc<Mutex<Vec<f64>>>>,
    /// Shared per-face mixing classes after all mixing-table and singleton
    /// edits, read by [`crate::physics::StarStructure::prepare_u`] for
    /// `u_flag`.
    pub u_mix_classes: Option<Arc<Mutex<Vec<MixClass>>>>,
    /// Optional hydro convection velocity cuts (`turb_info.f90:181-208`)
    /// applied as `set_no_mixing` before MLT when `u_flag` is on.
    pub u_conv_cuts: Option<crate::riemann::ConvectionCuts>,
    /// Shared start-of-step `(u_start, cs_start)` published by
    /// [`crate::physics::StarStructure::prepare`] (after remesh, before the
    /// step's first mixing pass) and reused across retries of that step.
    /// `q_k` stays on the current trial state (`turb_info.f90:189`).
    pub u_start_shared: Option<SharedUStart>,
    /// The per-face alpha read for the current formation (empty without
    /// a rule).
    pub(crate) alpha_face: Vec<f64>,
    /// The case's `other_cgrav` ([`crate::cgrav`]), formed on the state
    /// each formation mixes; `None`: [`crate::consts::G`] at every face.
    pub cgrav_rule: Option<crate::cgrav::Cgrav>,
    /// The per-face gravitational constant of the current formation
    /// (empty without a rule).
    pub(crate) cgrav_face: Vec<f64>,
    /// Rotation for the mixing-length theory of the mixing
    /// ([`crate::rotation::gradr_factors`], `#2225`); `None`: off, and a
    /// state that carries `j_rot` is refused.
    pub rotation: Option<crate::rotation::StructureRotation>,
    /// The factors formed by the mesh on the state entering the try's mass
    /// change, which the mixing reads in place of its own state's
    /// ([`crate::rotation::MixingRotationRecord`], `#2225`); `None`, or no
    /// record for the try (no mass change): formed on the mixing's state.
    pub rotation_record: Option<crate::rotation::MixingRotationRecord>,
    /// The factor on the radiative gradient per face of the current
    /// formation (empty: `1`), read by the face profile and predictive
    /// mixing.
    pub(crate) gradr_face: Vec<f64>,
    /// MESA's `use_T_tau_gradr_factor` ([`crate::photosphere`]): its
    /// factor joins [`Self::gradr_face`]; `None`: off.
    pub t_tau_gradr: Option<crate::photosphere::TTauGradr>,
    /// Optional shared realized mixing blocks for `STAR_MIX_CARRIES_HEAT` (D2).
    pub mix_flux: Option<crate::mix_heat::SharedMixBlocks>,
    /// `(age, dt, a)` of the last first pass.
    first_pass: Option<(f64, f64, Vec<f64>, Vec<MixClass>)>,
    /// Lab diagnostic: the face table of the last call.
    pub face_log: Option<FaceLog>,
    /// MESA's `mass_conv_core` (g) from the mixing table whose
    /// coefficients the step used (the try's first pass under
    /// `keep_first_pass_d`, else its last;
    /// [`crate::mixinfo::MixTable::mass_conv_core`]), for the
    /// history column (lab, `#2225`; MESA reads the boundaries of the
    /// step's own `set_mixing_info`, on the mesh of the step,
    /// `star/private/report.f90:456-475`). Needs the mixing table.
    pub core_mass: Option<Arc<Mutex<f64>>>,
    /// The same for this crate's `mass_conv_env` (g): the mass above the
    /// bottom of the outermost convective region of that table
    /// ([`crate::mixinfo::MixTable::mass_conv_env`], lab, `#2225`). Needs
    /// the mixing table.
    pub env_mass: Option<Arc<Mutex<f64>>>,
    /// MESA's `conv_mx1_top`, `conv_mx1_bot`, `conv_mx2_top`,
    /// `conv_mx2_bot` of the same table
    /// ([`crate::mixinfo::MixTable::conv_mx`]), for the history columns;
    /// set with [`ConvectiveMixing::core_mass`].
    pub conv_mx: Option<Arc<Mutex<[f64; 4]>>>,
    /// Optional end-of-run cell `mixing_type` snapshot for
    /// `StarHooks::after_evolve` (`None` on non-hooked runs).
    pub end_classes: Option<Arc<Mutex<Vec<MixClass>>>>,
    /// Optional end-of-run mixing/gradient snapshot for
    /// `StarHooks::after_evolve` (`None` unless `other_adjust_mlt_gradt_fraction`
    /// is installed).
    pub end_mix_diag: Option<Arc<Mutex<Option<crate::hooks::EndMixDiag>>>>,
    /// Shared flag indicating whether any convective region is currently a
    /// helium-burning convective region (for `stop_at_phase_TP_AGB`).
    pub burn_he_conv: Option<Arc<Mutex<bool>>>,
    /// `conv_core_gap_dq_limit` of that column (default 0,
    /// `star/defaults/controls.defaults:850-857`).
    pub conv_core_gap_dq_limit: f64,
    /// The Ledoux composition term (`#2225`, P3a); required under
    /// [`Criterion::Ledoux`] and refused otherwise.
    pub ledoux: Option<LedouxTerm>,
    /// Why the Ledoux composition term could not be built, if it could
    /// not; the mixing reports it when it refuses the step.
    pub ledoux_unavailable: Option<String>,
    /// Whether `calculate_Brunt_B` is enabled (`hydro_vars.f90:1087`).
    /// When `false`, `gradL_composition_term` is zero everywhere.
    pub calculate_brunt_b: bool,
    /// MESA's overshooting at the convective boundaries (`#2225`, P3a;
    /// no sets, MESA's default: none, and the plain path).
    pub overshoot: Overshoot,
    /// Mass and charge numbers `(A, Z)` of each species, in state order,
    /// for the hydrogen and helium fractions of the burning classes and
    /// the central `Ye` of `set_min_D_mix`.
    pub species: Vec<(f64, f64)>,
    /// MESA's `remove_mixing_glitches` (`#2225`, P3a; `None`: off, while
    /// MESA's default is on).
    pub glitches: Option<Glitches>,
    /// MESA's `set_min_D_mix` (`None`: off, MESA's default).
    pub min_d_mix: Option<MinDMix>,
    /// `T_mix_limit` (K; default `0`, off): the convective envelope
    /// above that temperature mixed to the surface
    /// ([`crate::mixinfo::MixTable::mix_envelope`]).
    pub t_mix_limit: f64,
    /// `prune_bad_cz_min_Hp_height` (default `0`, off): convective zones
    /// thinner than this fraction of the mean pressure scale height with
    /// negligible burning are cleared to radiative (`mix_info.f90:675-690`).
    pub prune_bad_cz_min_hp_height: f64,
    /// `prune_bad_cz_min_log_eps_nuc` (default `-99`): log10 burning-rate
    /// threshold below which a thin convective zone may be pruned.
    pub prune_bad_cz_min_log_eps_nuc: f64,
    /// The rotational stage of the mixing table, with rotation on
    /// ([`crate::rotation_hook`]).
    pub rotation_hook: Option<crate::rotation_hook::RotationHook>,
    /// MESA's `mlt_make_surface_no_mixing` (default off): the surface face
    /// of the mixing table does not mix
    /// ([`crate::mixinfo::MixTable::set_surface_no_mixing`]). Acts only
    /// through the mixing table; without it the surface face never mixes
    /// in this engine, so the switch changes nothing there.
    pub surface_no_mixing: bool,
    /// MESA's predictive mixing (`#2225`, P3b; `None`: off, MESA's
    /// default).
    pub predictive: Option<crate::predictive_trial::PredictiveMixing>,
    /// MESA's convective premixing at the try's premix stage (`#2225`;
    /// `None`: off, MESA's default).
    pub premix: Option<crate::premix_cells::PremixStage>,
    /// The try's no-mixing mask per face (MESA's mixing type codes,
    /// [`face_profile_masked`]; empty: none), set by phase separation
    /// ([`crate::phase_separation::PhaseSeparation::mask`]).
    pub no_mixing_faces: Vec<i8>,
}

/// MESA's `remove_mixing_singletons` on the face coefficients `a` (length
/// `nz + 1`, `a[k] = cdc_k / dm_bar_k`, `a[0] = a[nz] = 0`). MESA's faces
/// `1..=nz` are faces `0..nz` here; the surface face here is always
/// unmixed, so only the interior faces and the centre end are treated, in
/// MESA's order and in place.
fn remove_singletons(a: &mut [f64], dm: &[f64]) {
    let nz = dm.len();
    if nz < 3 {
        return;
    }
    let dm_bar = |k: usize| 0.5 * (dm[k - 1] + dm[k]);
    for k in 1..nz - 1 {
        if a[k] == 0.0 {
            if a[k - 1] != 0.0 && a[k + 1] != 0.0 {
                let cdc =
                    0.5 * (a[k - 1] * dm_bar(k - 1) + a[k + 1] * dm_bar(k + 1));
                a[k] = cdc / dm_bar(k);
            }
        } else if a[k - 1] == 0.0 && a[k + 1] == 0.0 {
            a[k] = 0.0;
        }
    }
    // MESA's face nz (here nz - 1), with only its outer neighbour.
    let k = nz - 1;
    if a[k] == 0.0 {
        if a[k - 1] != 0.0 {
            a[k] = a[k - 1] * dm_bar(k - 1) / dm_bar(k);
        }
    } else if a[k - 1] == 0.0 {
        a[k] = 0.0;
    }
}

/// MESA's default `sig_term_limit` (`controls.defaults`).
pub const SIG_TERM_LIMIT: f64 = 1e13;

/// MESA's limit on the mixing coefficients (`get_convection_sigmas`,
/// `mix_info.f90:1433-1445` at `26.4.1`) on the face coefficients `a`
/// (length `nz + 1`, g/s, faces surface first) of cells of mass `dm` (g)
/// over a step `dt` (s): nothing if every `a < 1`, otherwise each mixed
/// face is capped at `limit * min(dm_k, dm_{k-1}) / dt`. MESA's defaults
/// text gives the reason: with `c = dt a / dm` the composition matrix is
/// ill-conditioned once `2 c >> 1`; above `c ~ 1e16` the solve no longer
/// conserves each cell's nucleons to the sum limit (lab `#2225`).
///
/// Returns whether it ran: MESA's second limit, "limit sigma to avoid
/// negative mass fractions" ([`crate::sig_limit`]), follows it only then.
pub fn limit_sig(a: &mut [f64], dm: &[f64], dt: f64, limit: f64) -> bool {
    if a.iter().all(|&v| v < 1.0) {
        return false;
    }
    let nz = dm.len();
    for (k, v) in a.iter_mut().enumerate().take(nz) {
        if *v == 0.0 {
            continue;
        }
        let m = if k > 0 { dm[k].min(dm[k - 1]) } else { dm[k] };
        let lim = limit * m / dt;
        if *v > lim {
            *v = lim;
        }
    }
    true
}

/// The faces' mixing of one transport call, formed before anything is
/// mixed ([`ConvectiveMixing::form`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Formed {
    /// Face coefficients `a_k = (4 pi r^2 rho)^2 D / dm_bar` (g s^-1, per
    /// face, `nz + 1`).
    pub a: Vec<f64>,
    /// Face mixing coefficients `D` (cm^2 s^-1, `nz`; face 0 unused).
    pub d_face: Vec<f64>,
    /// The faces' temperature gradient `dlnT/dlnP` from the convection
    /// (MESA's `s% gradT`, dimensionless, `nz`; face 0 unused), which the
    /// element diffusion reads (`element_diffusion.f90:565`).
    pub grad_t: Vec<f64>,
    /// The faces' mixing classes as formed (`nz`; face 0 unused): what the
    /// element diffusion's calls take as the convective core (`#2411`).
    pub class: Vec<MixClass>,
    /// Face geometry `(4 pi r^2 rho_face)^2 / dm_bar` (empty unless
    /// `STAR_SPECIES_D=follow` is active with a following rotation hook).
    pub geom: Vec<f64>,
    /// Mixing boundaries saved when `geom` is populated.
    pub bdys: Vec<MixBdy>,
    /// Whether `form()` reused an already-stored first-pass `a` for this
    /// `(age, dt)` (`keep_first_pass_d`).
    pub held_first_pass: bool,
}

/// Inputs needed to compute `[convective, gradr > grada]` faces for a start
/// state before step 1 remesh ([`compute_mesa_faces_with`]).
pub(crate) struct StartFaceInputs<'a> {
    pub conv: Convection,
    pub cgrav_rule: Option<&'a crate::cgrav::Cgrav>,
    pub ledoux:
        Option<(&'a Arc<spyres_next_eos::FastEos>, crate::ledoux::Smoothing)>,
    pub ledoux_unavailable: Option<&'a str>,
    pub calculate_brunt_b: bool,
    pub rotation: Option<&'a crate::rotation::StructureRotation>,
    pub t_tau_gradr: Option<&'a crate::photosphere::TTauGradr>,
    pub no_mixing_faces: &'a [i8],
}

/// Computes `[convective, gradr > grada]` (`nz` entries, face 0
/// `[false, false]`) for `state` and its EOS/opacity `derived`, matching
/// [`ConvectiveMixing::form`] without mutating mixing state or running
/// mixing-table/diffusion side effects.
///
/// # Errors
/// Propagates `cgrav`, Ledoux, rotation, `t_tau_gradr`, or MLT face errors.
pub(crate) fn compute_mesa_faces_with<P: MathPolicy>(
    state: &State,
    derived: &Derived,
    inp: &StartFaceInputs<'_>,
) -> Result<Vec<[bool; 2]>, EngineError> {
    let nz = state.n_zones();
    if nz < 2 {
        return Ok(vec![[false, false]; nz]);
    }
    let mix_err = |message: String| EngineError::Component {
        component: "star-convective-mixing",
        message,
    };
    if !inp.no_mixing_faces.is_empty() && inp.no_mixing_faces.len() != nz {
        return Err(mix_err(format!(
            "the no-mixing mask has {} faces, the state {nz}",
            inp.no_mixing_faces.len()
        )));
    }
    let cgrav_face = match inp.cgrav_rule {
        None => Vec::new(),
        Some(rule) => rule
            .evaluate(state, &derived.eos.ln_p.val)
            .map_err(mix_err)?,
    };
    let glc = match (&inp.conv.criterion, inp.ledoux, inp.calculate_brunt_b) {
        (Criterion::Schwarzschild, None, _)
        | (Criterion::Ledoux(_), _, false) => Vec::new(),
        (Criterion::Ledoux(_), Some((eos, smoothing)), true) => {
            crate::ledoux_term::composition_term_cgrav::<P>(
                state,
                derived,
                eos,
                (smoothing, &cgrav_face),
            )
            .map_err(mix_err)?
        }
        (Criterion::Ledoux(_), None, true) => {
            return Err(mix_err(format!(
                "the Ledoux criterion needs its composition term{}",
                inp.ledoux_unavailable
                    .map_or_else(String::new, |e| format!(": {e}"))
            )));
        }
        (Criterion::Schwarzschild, Some(_), _) => {
            return Err(mix_err(
                "a Ledoux composition term under the Schwarzschild criterion"
                    .into(),
            ));
        }
    };
    let mut gradr_face =
        crate::rotation::gradr_factors::<P>(inp.rotation, state)
            .map_err(mix_err)?;
    if let Some(tg) = inp.t_tau_gradr {
        let (relation, tau_factor) = tg.now();
        let g = crate::photosphere::phot_profile::<P>(
            state,
            &derived.kap.kap.val,
            relation,
            (tau_factor, tg.tau_base),
            true,
        )
        .map_err(mix_err)?
        .gradr;
        if gradr_face.is_empty() {
            gradr_face = g;
        } else {
            for (a, b) in gradr_face.iter_mut().zip(&g) {
                *a *= b;
            }
        }
    }
    // Under `MltOption::Tdc`, empty `steps` evaluates Cox at every face,
    // giving the start state's `grad_rad` and convective class without
    // requiring prior-step TDC speeds.
    let prof = face_profile_cgrav::<P>(
        state,
        derived,
        inp.conv,
        &glc,
        Vec::new(),
        (&gradr_face, inp.no_mixing_faces, &[], &cgrav_face),
    )?;
    let grada = &derived.eos.grad_ad.val;
    if grada.len() != nz {
        return Err(mix_err(format!(
            "EOS grad_ad has {} entries for {nz} zones",
            grada.len()
        )));
    }
    Ok((0..nz)
        .map(|k| {
            [
                k > 0 && prof[k].2 == MixClass::Convective,
                k > 0 && prof[k].1.grad_rad.val() > grada[k],
            ]
        })
        .collect())
}

impl ConvectiveMixing {
    /// Computes `[convective, gradr > grada]` (`nz` entries, face 0
    /// `[false, false]`) for `state` and its EOS/opacity `derived`, matching
    /// [`Self::form`] without mutating `self` or running mixing-table side
    /// effects. Used to seed [`Self::mesa_faces`] on a start model before the
    /// first remesh (matching MESA's `set_vars` / `do_mix_info` on model
    /// load).
    ///
    /// # Errors
    /// Propagates `cgrav`, Ledoux, rotation, `t_tau_gradr`, or MLT face
    /// errors.
    pub fn compute_mesa_faces<P: MathPolicy>(
        &self,
        state: &State,
        derived: &Derived,
    ) -> Result<Vec<[bool; 2]>, EngineError> {
        let inp = StartFaceInputs {
            conv: self.conv,
            cgrav_rule: self.cgrav_rule.as_ref(),
            ledoux: self.ledoux.as_ref().map(|l| (&l.eos, l.smoothing)),
            ledoux_unavailable: self.ledoux_unavailable.as_deref(),
            calculate_brunt_b: self.calculate_brunt_b,
            rotation: self.rotation.as_ref(),
            t_tau_gradr: self.t_tau_gradr.as_ref(),
            no_mixing_faces: &self.no_mixing_faces,
        };
        compute_mesa_faces_with::<P>(state, derived, &inp)
    }

    /// MESA's convective premixing of the trial `state` (microphysics
    /// `derived`, step `dt`), when it is on: the faces start classed with
    /// the composition term of `state` itself (MESA's `set_vars` before
    /// and after premixing, `star/private/evolve.f90:606-616`), not held,
    /// so that the try's mixing computes its own from the premixed state
    /// (`#2225`).
    ///
    /// # Errors
    ///
    /// When premixing is refused or fails.
    pub fn premix<P: MathPolicy>(
        &mut self,
        state: &mut State,
        derived: &Derived,
        dt: f64,
    ) -> Result<(), EngineError> {
        let Some(premixer) = &self.premix else {
            return Ok(());
        };
        let fail = |message: String| EngineError::Component {
            component: "star-conv-premix",
            message,
        };
        if state.u.is_some() {
            // `#2225`: no case checks premixing with the cell velocity.
            return Err(fail(
                "conv_premix with the cell velocity u (u_flag) is not \
                 supported"
                    .to_owned(),
            ));
        }
        // Rotational `ft_rot / fp_rot` factors (`turb_info.f90:125-129`);
        // `conv_premix` leaves `state.j_rot` and `state.dm` bit-identical so
        // total angular momentum `J = sum dm_k j_rot_k` is unchanged
        // (`evolve.f90:609-616`).
        let gradr_face =
            crate::rotation::gradr_factors::<P>(self.rotation.as_ref(), state)
                .map_err(fail)?;
        let glc = match (
            &self.conv.criterion,
            &self.ledoux,
            self.calculate_brunt_b,
        ) {
            (Criterion::Ledoux(_), Some(l), true) => {
                crate::ledoux_term::composition_term::<P>(
                    state,
                    derived,
                    &l.eos,
                    l.smoothing,
                )
                .map_err(fail)?
            }
            (Criterion::Ledoux(_), None, true) => {
                return Err(fail(
                    "the Ledoux criterion needs its composition term"
                        .to_owned(),
                ))
            }
            (Criterion::Ledoux(_), _, false)
            | (Criterion::Schwarzschild, _, _) => Vec::new(),
        };
        let nz = state.n_zones();
        let alpha = match &self.alpha_slot {
            Some(slot) => slot.held(nz).map_err(fail)?,
            None => Vec::new(),
        };
        // Under TDC each face takes the step's start speed and the try's
        // step, as the mixing's own evaluation does.
        let tdc = match self.conv.option {
            MltOption::Tdc(_) => steps_from(self.tdc_start.as_ref(), state, dt),
            _ => Vec::new(),
        };
        let (eps, out) = premixer
            .run::<P>(
                state,
                derived,
                self.conv,
                alpha,
                &glc,
                &tdc,
                &gradr_face,
                dt,
            )
            .map_err(fail)?;
        // With premix heating on, the energy equation's start energy is the
        // state's before premixing, so the energy change premixing made is
        // given back as heat with no further term, as MESA's eps_pre_mix
        // does against an energy_start taken after premixing
        // (hydro_energy.f90:259-260, struct_burn_mix.f90:302); it is only
        // reported here.
        let de: f64 =
            eps.iter().zip(&state.dm).map(|(e, dm)| e * dm * dt).sum();
        crate::diag::set(
            "premix",
            format!(
                "{} cells absorbed in {} advances, {} cell updates, {:.3} s, energy change {:.3e} erg; fast path {} cells solved, {} faces evaluated, {} carried, {} on demand, largest sensitivity ratio {:.3}, repeated {}",
                out.report.absorbed,
                out.report.advances,
                out.report.cells_updated,
                out.wall,
                -de,
                out.fast.solved,
                out.fast.evaluated,
                out.fast.carried,
                out.fast.on_demand,
                out.fast.max_ratio,
                u8::from(out.repeated)
            ),
        );
        Ok(())
    }

    /// Writes the convective boundaries of the face classes `class` and
    /// the step's length `dt` (s) to [`Self::conv_bdys`], when shared.
    pub(crate) fn record_boundaries(&self, class: &[MixClass], dt: f64) {
        if let Some(slot) = &self.conv_bdys {
            let (loc, top) = crate::mixinfo::convective_boundary_faces(class);
            if let Ok(mut g) = slot.lock() {
                *g = Some(crate::remesh::StepBoundaries {
                    dt,
                    nz: class.len(),
                    loc,
                    top,
                });
            }
        }
    }

    /// MESA's second limit ([`SigLimit::apply`]) on the coefficients `a`
    /// of `state` over the regions `bdys`, after the first limit ran.
    fn limit_sig_high_tc<P: MathPolicy>(
        &self,
        a: &mut [f64],
        bdys: &[MixBdy],
        state: &State,
        dt: f64,
    ) -> Result<(), EngineError> {
        let nz = state.n_zones();
        let t_center = P::exp(state.ln_t[nz - 1]);
        if self.sig_limit.factor_at(t_center).is_none() {
            return Ok(());
        }
        // `q` and `m` as the mixing table forms them
        // ([`crate::mixstages::mix_table`]).
        let m = face_masses(&state.dm);
        let xmstar = m[0];
        let q: Vec<f64> = m.iter().map(|v| v / xmstar).collect();
        let x = |j: usize, k: usize| state.x.get(j, k);
        let cells = SigCells {
            t_center,
            q: &q,
            m: &m,
            xmstar,
            dm: &state.dm,
            x: &x,
            n_species: state.x.n_species(),
        };
        self.sig_limit
            .apply(a, bdys, &cells, dt)
            .map(|_| ())
            .map_err(|message| EngineError::Component {
                component: "star-convective-mixing",
                message,
            })
    }

    /// The first half of a transport call: the faces' mixing (the Ledoux
    /// term, the face profile, the mixing table where it is on, singleton
    /// removal and the sig cap) formed from `state` before anything is
    /// mixed, with the bookkeeping of the call (face D, core mass, logs).
    /// [`Self::apply`] then mixes with it; `split_step` is the two in turn.
    ///
    /// # Errors
    ///
    /// As the transport's `split_step`.
    #[allow(clippy::too_many_lines)]
    pub fn form<P: MathPolicy>(
        &mut self,
        state: &State,
        derived: &Derived,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<Formed, EngineError> {
        let nz = state.n_zones();
        // MESA sets `cgrav` before the mixing information of each update
        // of the variables (`hydro_vars.f90:525`).
        self.cgrav_face = match &self.cgrav_rule {
            None => Vec::new(),
            Some(rule) => rule.evaluate(state, &derived.eos.ln_p.val).map_err(
                |message| EngineError::Component {
                    component: "star-convective-mixing",
                    message,
                },
            )?,
        };
        let glc = match (
            &self.conv.criterion,
            &mut self.ledoux,
            self.calculate_brunt_b,
        ) {
            (Criterion::Schwarzschild, None, _)
            | (Criterion::Ledoux(_), _, false) => Vec::new(),
            (Criterion::Ledoux(_), Some(l), true) => {
                l.cgrav.clone_from(&self.cgrav_face);
                l.term::<P>(state, derived, dt)?
            }
            (Criterion::Ledoux(_), None, true) => {
                return Err(EngineError::Component {
                    component: "star-convective-mixing",
                    message: format!(
                        "the Ledoux criterion needs its composition term{}",
                        self.ledoux_unavailable
                            .as_ref()
                            .map_or_else(String::new, |e| format!(": {e}"))
                    ),
                })
            }
            (Criterion::Schwarzschild, Some(_), _) => {
                return Err(EngineError::Component {
                    component: "star-convective-mixing",
                    message: "a Ledoux composition term under the Schwarzschild criterion".into(),
                })
            }
        };
        match &self.alpha_slot {
            Some(slot) => {
                self.alpha_face = slot.held(nz).map_err(|message| {
                    EngineError::Component {
                        component: "star-convective-mixing",
                        message,
                    }
                })?;
            }
            None => self.alpha_face.clear(),
        }
        let recorded = match (&self.rotation_record, &state.j_rot) {
            (Some(r), Some(_)) if self.rotation.is_some() => r.read(state),
            _ => Ok(None),
        };
        self.gradr_face = recorded
            .and_then(|g| match g {
                Some(g) => Ok(g),
                None => crate::rotation::gradr_factors::<P>(
                    self.rotation.as_ref(),
                    state,
                ),
            })
            .map_err(|message| EngineError::Component {
                component: "star-convective-mixing",
                message,
            })?;
        if let Some(tg) = &self.t_tau_gradr {
            let (relation, tau_factor) = tg.now();
            let g = crate::photosphere::phot_profile::<P>(
                state,
                &derived.kap.kap.val,
                relation,
                (tau_factor, tg.tau_base),
                true,
            )
            .map_err(|message| EngineError::Component {
                component: "star-convective-mixing",
                message,
            })?
            .gradr;
            if self.gradr_face.is_empty() {
                self.gradr_face = g;
            } else {
                // MESA's `ft_rot / fp_rot * gradr_factor(k)`
                // (`turb_info.f90:126`).
                for (a, b) in self.gradr_face.iter_mut().zip(&g) {
                    *a *= b;
                }
            }
        }
        if !self.no_mixing_faces.is_empty() && self.no_mixing_faces.len() != nz
        {
            return Err(EngineError::Component {
                component: "star-convective-mixing",
                message: format!(
                    "the no-mixing mask has {} faces, the state {nz}",
                    self.no_mixing_faces.len()
                ),
            });
        }
        // MESA's `XH1` and `dominant_iso_for_thermohaline` of each face
        // (`turb_support.f90:173-174`), read by the thermohaline options
        // other than `'Kippenhahn'`.
        let thermo = match self.conv.criterion {
            Criterion::Ledoux(l)
                if l.thermohaline != ThermohalineOption::Kippenhahn =>
            {
                crate::mlt::thermo_faces(&state.x, &self.species).map_err(
                    |message| EngineError::Component {
                        component: "star-convective-mixing",
                        message,
                    },
                )?
            }
            _ => Vec::new(),
        };
        let mask: std::borrow::Cow<'_, [i8]> = match self.u_conv_cuts {
            Some(cuts) if nz > 1 => {
                let slot = self.u_start_shared.as_ref().ok_or_else(|| {
                    EngineError::Component {
                        component: "convective-mixing",
                        message: "u_flag: start (u, cs) slot was not wired"
                            .into(),
                    }
                })?;
                let guard =
                    slot.lock().map_err(|_| EngineError::Component {
                        component: "convective-mixing",
                        message: "u_flag: start (u, cs) lock poisoned".into(),
                    })?;
                let (u_start, cs_start) =
                    guard.as_ref().ok_or_else(|| EngineError::Component {
                        component: "convective-mixing",
                        message: "u_flag: start (u, cs) missing before mixing"
                            .into(),
                    })?;
                if u_start.len() != nz || cs_start.len() != nz {
                    return Err(EngineError::Component {
                        component: "convective-mixing",
                        message: format!(
                            "u_flag: start (u, cs) length mismatch \
                             (u_start={}, cs_start={}, expected {nz})",
                            u_start.len(),
                            cs_start.len()
                        ),
                    });
                }
                let mut m_face = vec![0.0_f64; nz];
                let mut acc = state.inner.m;
                for k in (0..nz).rev() {
                    acc += state.dm[k];
                    m_face[k] = acc;
                }
                let xmstar = (acc - state.inner.m).max(1.0e-99);
                let mut merged = if self.no_mixing_faces.is_empty() {
                    vec![0_i8; nz]
                } else {
                    self.no_mixing_faces.clone()
                };
                for k in 1..nz {
                    if merged[k] != 0 {
                        continue;
                    }
                    // `turb_info.f90:189` reads `s% q(k)` (the current
                    // trial's mass fraction) alongside start `(u, cs)`.
                    let q_k = (m_face[k] - state.inner.m) / xmstar;
                    if crate::riemann::cut_convection(
                        k,
                        q_k,
                        u_start,
                        cs_start[k],
                        true,
                        cuts,
                    ) {
                        merged[k] = -2;
                    }
                }
                std::borrow::Cow::Owned(merged)
            }
            _ => std::borrow::Cow::Borrowed(&self.no_mixing_faces),
        };
        let prof = match self.conv.option {
            // The trial's speeds are the start speeds until the structure
            // writes the try's own ([`crate::conv_speed`]).
            MltOption::Tdc(_) => face_profile_cgrav::<P>(
                state,
                derived,
                self.conv,
                &glc,
                steps_from(self.tdc_start.as_ref(), state, dt),
                (&self.gradr_face, &mask, &thermo, &self.cgrav_face),
            )?,
            _ => face_profile_cgrav::<P>(
                state,
                derived,
                self.conv,
                &glc,
                Vec::new(),
                (&self.gradr_face, &mask, &thermo, &self.cgrav_face),
            )?,
        };
        work.record(WorkEvent::ProviderZones, 0);
        let want_geom = self
            .rotation_hook
            .as_ref()
            .is_some_and(|h| h.species_d_follow && h.follow);
        let mut geom = if want_geom {
            vec![0.0; nz + 1]
        } else {
            Vec::new()
        };
        let mut a = vec![0.0; nz + 1];
        let mut d_face = vec![0.0; nz];
        let mut floor_only = vec![false; nz];
        let mut logged =
            self.face_log.as_ref().map(|_| vec![[f64::NAN; 4]; nz]);
        let (mut core, mut env) = (None, None);
        let mut edge_mass: Option<f64> = None;
        let mut core_over: Option<OvershootSet> = None;
        let mut conv_mx = None;
        // MESA's mixing regions for the second limit
        // ([`crate::sig_limit::locate_mixing_boundaries`]): of the table
        // before overshooting, or of the mixing-length pass.
        let bdys;
        let mut classes: Vec<MixClass> = prof.iter().map(|p| p.2).collect();
        let mut end_conv_bdy_loc =
            self.end_mix_diag.as_ref().map(|_| Vec::new());
        let mut end_grad_ad = self.end_mix_diag.as_ref().map(|_| Vec::new());
        let mut end_gradt_frac = self.end_mix_diag.as_ref().map(|_| Vec::new());
        if (self.core_mass.is_some() || self.env_mass.is_some())
            && !self.table_on()
        {
            return Err(EngineError::Component {
                component: "star-convective-mixing",
                message: "the core or envelope mass of the mixing table needs the mixing table (glitch removal, overshoot, predictive mixing or a D_mix floor)".into(),
            });
        }
        // MESA's `s% gradT` after the mixing information: the convection's
        // value, `gradr` where a face was switched to radiative.
        let mut grad_t: Vec<f64> =
            prof.iter().map(|p| p.1.grad_t.val()).collect();
        if self.table_on() {
            // MESA's sigma reads `D_mix` (`get_convection_sigmas`,
            // `star/private/mix_info.f90:1406-1423`), with this crate's face
            // density as on the plain path.
            let (t, b, set) = self.mixing_table::<P>(
                state,
                derived,
                &prof,
                &glc,
                dt,
                end_conv_bdy_loc.as_mut(),
            )?;
            bdys = b;
            core_over = set;
            for k in 1..nz {
                let r = P::exp(state.ln_r[k]);
                let s = FOUR_PI * r * r * prof[k].0;
                let dm_bar = 0.5 * (state.dm[k - 1] + state.dm[k]);
                let g = s * s / dm_bar;
                if want_geom {
                    geom[k] = g;
                }
                a[k] = s * s * t.d[k] / dm_bar;
            }
            d_face[1..nz].copy_from_slice(&t.d[1..nz]);
            if !t.floor_only.is_empty() && t.floor_only.len() != nz {
                return Err(crate::mixstages::mix_error(format!(
                    "mixing table floor_only length {} != n_zones {nz}",
                    t.floor_only.len()
                )));
            }
            if t.floor_only.len() == nz {
                floor_only.clone_from(&t.floor_only);
            }
            grad_t.clone_from(&t.grad_t);
            if self.core_mass.is_some() {
                core = Some(t.mass_conv_core(self.conv_core_gap_dq_limit));
            }
            if self.env_mass.is_some() {
                env = Some(t.mass_conv_env());
            }
            if self.conv_mx.is_some() {
                conv_mx = Some(t.conv_mx());
            }
            if !t.class.is_empty() && t.class.len() != nz {
                return Err(crate::mixstages::mix_error(format!(
                    "mixing table class length {} != n_zones {nz}",
                    t.class.len()
                )));
            }
            if t.class.len() == nz {
                classes.clone_from(&t.class);
            }
            if let Some(slot) = &self.gradt_fraction_slot {
                let m_face_raw = face_masses(&state.dm);
                let t_arr: Vec<f64> =
                    state.ln_t.iter().map(|&v| P::exp(v)).collect();
                let rho_arr: Vec<f64> =
                    state.ln_rho.iter().map(|&v| P::exp(v)).collect();
                let p_arr: Vec<f64> =
                    derived.eos.ln_p.val.iter().map(|&v| P::exp(v)).collect();
                let m_face: Vec<f64> =
                    m_face_raw.iter().map(|&m| state.inner.m + m).collect();
                let view = crate::hooks::OtherGradTFractionView {
                    d_mix: &t.d,
                    conv_vel: &t.conv_vel,
                    t: &t_arr,
                    rho: &rho_arr,
                    p: &p_arr,
                    opacity: &derived.kap.kap.val,
                    cp: &derived.eos.cp.val,
                    r: &t.r,
                    m_face: &m_face,
                    cgrav: &t.cgrav,
                    alpha: self.conv.alpha,
                    min_d_mix: self
                        .min_d_mix
                        .as_ref()
                        .map_or(0.0, |md| md.min_d_mix),
                };
                slot.form(&view).map_err(crate::mixstages::mix_error)?;
                // Update `grad_t` after the hook populates `slot`, matching
                // `physics.rs` (`frac * grad_ad + (1 - frac) * grad_rad`).
                for (k, gt) in grad_t.iter_mut().enumerate().skip(1) {
                    if let Some(frac) = slot.get(k) {
                        *gt = frac * t.grada[k]
                            + (1.0 - frac) * prof[k].1.grad_rad.val();
                    }
                }
                if let Some(vf) = end_gradt_frac.as_mut() {
                    *vf =
                        (0..nz).map(|k| slot.get(k).unwrap_or(-1.0)).collect();
                }
            }
            if let Some(ga) = end_grad_ad.as_mut() {
                ga.clone_from(&t.grada);
            }
            if let Some(l) = logged.as_mut() {
                for (k, e) in l.iter_mut().enumerate() {
                    *e = [
                        f64::from(t.class[k] as i8),
                        t.d[k],
                        t.grada[k],
                        t.grad_l[k],
                    ];
                }
            }
        } else {
            let class: Vec<MixClass> = prof.iter().map(|p| p.2).collect();
            if self.conv_mx.is_some() {
                // The table for its convective regions only
                // ([`crate::recipe::StarConfig::conv_mx_rows`]); its own
                // record of the boundaries is replaced just below.
                let (t, _, _) = self
                    .mixing_table::<P>(state, derived, &prof, &glc, dt, None)?;
                conv_mx = Some(t.conv_mx());
            }
            self.record_boundaries(&class, dt);
            bdys = locate_mixing_boundaries(&class);
            for k in 1..nz {
                let r = P::exp(state.ln_r[k]);
                let s = FOUR_PI * r * r * prof[k].0;
                let dm_bar = 0.5 * (state.dm[k - 1] + state.dm[k]);
                let d = prof[k].1.d_mix.val().max(MIN_D_MIX);
                a[k] = s * s * d / dm_bar;
                d_face[k] = d;
            }
        }
        if self.remove_singletons {
            let mixed: Vec<bool> = a.iter().map(|v| *v != 0.0).collect();
            remove_singletons(&mut a, &state.dm);
            // A face unmixed here is MESA's `set_use_gradr`.
            for k in 1..nz {
                if mixed[k] && a[k] == 0.0 {
                    grad_t[k] = prof[k].1.grad_rad.val();
                    classes[k] = MixClass::None;
                }
            }
        }
        if limit_sig(&mut a, &state.dm, dt, self.sig_term_limit) {
            self.limit_sig_high_tc::<P>(&mut a, &bdys, state, dt)?;
        }
        let (held, held_classes) = if self.keep_first_pass_d {
            apply_first_pass_hold(
                &mut self.first_pass,
                state.age,
                dt,
                &mut a,
                &classes,
            )
        } else {
            (false, None)
        };
        if let (Some(why), Some(c)) = (&self.edge_guard, &self.composer) {
            if let Some(i) =
                c.net.species.names().iter().position(|n| *n == "h1")
            {
                let grad_rad: Vec<f64> =
                    prof.iter().map(|(_, o, _)| o.grad_rad.val()).collect();
                let inputs = crate::edge::EdgeInputs {
                    over: None,
                    grad_rad: &grad_rad,
                    kap: &derived.kap.kap.val,
                    grad_ad: &derived.eos.grad_ad.val,
                    ln_t: &state.ln_t,
                };
                if crate::edge::EdgeMem::default().has_core(
                    state,
                    state.x.species(i),
                    &inputs,
                ) {
                    return Err(EngineError::Component {
                        component: "star-convective-mixing",
                        message: format!(
                            "core_edge was asked for by name and a hydrogen \
                             core appeared, but it {why}"
                        ),
                    });
                }
            }
        }
        if let (Some(e), Some(c)) = (&mut self.edge, &mut self.composer) {
            let h1 = c.net.species.names().iter().position(|n| *n == "h1");
            if let Some(i) = h1 {
                let grad_rad: Vec<f64> =
                    prof.iter().map(|(_, o, _)| o.grad_rad.val()).collect();
                let raw = OverRaw::new::<P>(state, &prof);
                let over = match core_over {
                    Some(set) => {
                        crate::edge::check_overshoot(&set).map_err(|m| {
                            EngineError::Component {
                                component: "star-convective-mixing",
                                message: format!("core_edge: {m}"),
                            }
                        })?;
                        Some(crate::edge::OverInputs {
                            set,
                            d_min: self.overshoot.d_min,
                            alpha: hp_limit(&self.overshoot, self.conv.alpha),
                            d: &raw.d,
                            r: &raw.r,
                            per_d: &raw.per_d,
                            ln_p: &derived.eos.ln_p.val,
                            cgrav: &self.cgrav_face,
                        })
                    }
                    None => None,
                };
                let inputs = crate::edge::EdgeInputs {
                    over,
                    grad_rad: &grad_rad,
                    kap: &derived.kap.kap.val,
                    grad_ad: &derived.eos.grad_ad.val,
                    ln_t: &state.ln_t,
                };
                // Where it applies: the edge in the steps with a hydrogen
                // core only, and BDF2 burning too unless it runs in all.
                #[allow(clippy::float_cmp)]
                let acts = !c.bdf2_by_core
                    || match self.edge_acts {
                        Some((age, d, v)) if age == state.age && d == dt => v,
                        _ => e.has_core(state, state.x.species(i), &inputs),
                    };
                self.edge_acts = Some((state.age, dt, acts));
                if let (true, Some(r)) = (acts, &self.edge_record) {
                    if let Ok(mut g) = r.lock() {
                        *g = Some("edge");
                    }
                }
                if c.bdf2_core_h && acts {
                    // Never the edge without it, gas added or not.
                    c.bdf2 = true;
                    c.edge_in_try = true;
                }
                if c.bdf2_by_core && !c.bdf2_core_h {
                    c.bdf2 = acts;
                    if !acts {
                        c.record_scheme("no hydrogen core");
                    }
                }
                let edge_classes = held_classes.as_deref().unwrap_or(&classes);
                let set = if acts {
                    e.apply(
                        state,
                        state.x.species(i),
                        edge_classes,
                        inputs,
                        dt,
                        &mut a,
                    )
                    .map_err(|e| match e {
                        crate::edge::EdgeError::Invalid(msg) => {
                            EngineError::Component {
                                component: "star-convective-mixing",
                                message: format!("core_edge: {msg}"),
                            }
                        }
                        // Radiative faces with excess > 0 are now crossed
                        // in `edge.rs`; keep explicit invalid errors fatal.
                        crate::edge::EdgeError::NotConnected {
                            face,
                            detail,
                        } => {
                            crate::diag::set("edge_crossed_radiative", detail);
                            EngineError::Solve(SolveError::Micro(
                                MicroError::OutOfDomain {
                                    provider: "core edge, border not connected",
                                    zone: face,
                                },
                            ))
                        }
                    })?
                } else {
                    None
                };
                if let Some(m) = set {
                    core = Some(m);
                    edge_mass = Some(m);
                }
            }
        }
        if !held && state.j_rot.is_some() && crate::diag::enabled() {
            let layers =
                crate::diag::conv_layers(&state.dm, state.inner.m, |k| {
                    classes[k] == MixClass::Convective
                });
            let mc_msun = core.map_or(f64::NAN, |m| m / crate::consts::M_SUN);
            crate::diag::set_conv_layers_mix(layers, mc_msun);
        }
        if let (Some(f), false) = (&self.face_d, held) {
            if let Ok(mut v) = f.lock() {
                v.clone_from(&d_face);
            }
        }
        if let (Some(f), false) = (&self.face_floor_only, held) {
            if let Ok(mut v) = f.lock() {
                v.clone_from(&floor_only);
            }
        }
        if let (Some(f), Some(c), false) = (&self.conv_mx, conv_mx, held) {
            if let Ok(mut v) = f.lock() {
                *v = c;
            }
        }
        if (self.end_classes.is_some() || self.u_mix_classes.is_some()) && !held
        {
            if let Some(f) = &self.end_classes {
                if let Ok(mut v) = f.lock() {
                    v.clone_from(&classes);
                }
            }
            if let Some(f) = &self.u_mix_classes {
                if let Ok(mut v) = f.lock() {
                    v.clone_from(&classes);
                }
            }
        }
        if let (Some(f), false) = (&self.end_mix_diag, held) {
            if let Ok(mut v) = f.lock() {
                let mut diag_grad_t = grad_t.clone();
                if !diag_grad_t.is_empty() {
                    diag_grad_t[0] = 0.0;
                }
                *v = Some(crate::hooks::EndMixDiag {
                    d_mix: d_face.clone(),
                    grad_t: diag_grad_t,
                    grad_ad: end_grad_ad.unwrap_or_default(),
                    grad_rad: prof.iter().map(|p| p.1.grad_rad.val()).collect(),
                    conv_bdy_loc: end_conv_bdy_loc.unwrap_or_default(),
                    gradt_fraction: end_gradt_frac.unwrap_or_default(),
                });
            }
        }
        if let (Some(f), Some(comp), false) =
            (&self.burn_he_conv, &self.composer, held)
        {
            let mut v = f.lock().map_err(|_| EngineError::Component {
                component: "star-convective-mixing",
                message: "burn_he_conv lock poisoned".to_owned(),
            })?;
            *v = crate::report::any_burn_he_conv_region(
                state,
                &comp.net.species,
                &classes,
                &crate::mixinfo::BurnRegions::default(),
            );
        }
        for (slot, value) in [(&self.core_mass, core), (&self.env_mass, env)] {
            if let (Some(f), Some(c), false) =
                (slot, value, held && edge_mass.is_none())
            {
                if let Ok(mut v) = f.lock() {
                    *v = c;
                }
            }
        }
        if let Some(f) = &self.face_log {
            if let Ok(mut v) = f.0.lock() {
                v.clear();
                let none = vec![[f64::NAN; 4]; nz];
                let l = logged.as_ref().unwrap_or(&none);
                v.extend(prof.iter().zip(&a).zip(l).zip(&grad_t).map(
                    |((((_, o, _), ak), e), gt)| {
                        [
                            o.grad_rad.val(),
                            if self.gradt_fraction_slot.is_some() {
                                *gt
                            } else {
                                o.grad_t.val()
                            },
                            o.d_mix.val(),
                            *ak,
                            e[0],
                            e[1],
                            e[2],
                            e[3],
                        ]
                    },
                ));
            }
        }
        if let Some(f) = &self.mixed_faces {
            if let Ok(mut v) = f.lock() {
                v.clear();
                v.extend(a.iter().map(|x| *x > 0.0));
            }
        }
        if let Some(f) = &self.mesh_mix_classes {
            if let Ok(mut v) = f.lock() {
                v.clone_from(&classes);
            }
        }
        if let Some(f) = &self.mesa_faces {
            if let Ok(mut v) = f.lock() {
                let grada = &derived.eos.grad_ad.val;
                v.clear();
                v.extend((0..nz).map(|k| {
                    [
                        k > 0 && classes[k] == MixClass::Convective,
                        k > 0 && prof[k].1.grad_rad.val() > grada[k],
                    ]
                }));
            }
        }
        if let Some(f) = &self.mesh_grads {
            if let Ok(mut v) = f.lock() {
                let grada = &derived.eos.grad_ad.val;
                v.clear();
                v.extend((0..nz).map(|k| [prof[k].1.grad_rad.val(), grada[k]]));
            }
        }
        if let Some(f) = &self.face_sig {
            if let Ok(mut v) = f.lock() {
                v.clone_from(&a);
            }
        }
        grad_t[0] = 0.0;
        Ok(Formed {
            a,
            d_face,
            grad_t,
            class: classes,
            geom,
            bdys: if want_geom { bdys } else { Vec::new() },
            held_first_pass: held,
        })
    }

    pub(crate) fn apply_species_d_follow<P: MathPolicy>(
        &mut self,
        formed: &mut Formed,
        mean_d_mix: &[f64],
        state: &State,
        dt: f64,
    ) -> Result<(), EngineError> {
        let nz = state.n_zones();
        if formed.geom.len() != nz + 1 || mean_d_mix.len() != nz {
            return Ok(());
        }
        if !formed.held_first_pass {
            for k in 1..nz {
                let d = if mean_d_mix[k] < 1e-10 {
                    0.0
                } else {
                    mean_d_mix[k]
                };
                formed.d_face[k] = d;
                formed.a[k] = formed.geom[k] * d;
            }
            if self.remove_singletons {
                remove_singletons(&mut formed.a, &state.dm);
            }
            if limit_sig(&mut formed.a, &state.dm, dt, self.sig_term_limit) {
                self.limit_sig_high_tc::<P>(
                    &mut formed.a,
                    &formed.bdys,
                    state,
                    dt,
                )?;
            }
            if self.keep_first_pass_d {
                self.first_pass = Some((
                    state.age,
                    dt,
                    formed.a.clone(),
                    formed.class.clone(),
                ));
            }
            if let Some(f) = &self.face_d {
                if let Ok(mut v) = f.lock() {
                    v.clone_from(&formed.d_face);
                }
            }
            if let Some(f) = &self.end_mix_diag {
                if let Ok(mut v) = f.lock() {
                    if let Some(diag) = v.as_mut() {
                        diag.d_mix.clone_from(&formed.d_face);
                    }
                }
            }
        } else if self.keep_first_pass_d {
            let _ = apply_first_pass_hold(
                &mut self.first_pass,
                state.age,
                dt,
                &mut formed.a,
                &formed.class,
            );
        }
        if let Some(f) = &self.mixed_faces {
            if let Ok(mut v) = f.lock() {
                v.clear();
                v.extend(formed.a.iter().map(|x| *x > 0.0));
            }
        }
        if let Some(f) = &self.face_sig {
            if let Ok(mut v) = f.lock() {
                v.clone_from(&formed.a);
            }
        }
        Ok(())
    }

    /// The second half of a transport call: mixes `state` with `formed`
    /// (coupled to the burn with the composer, else the mixing alone).
    ///
    /// # Errors
    ///
    /// As the transport's `split_step`.
    pub fn apply<P: MathPolicy>(
        &mut self,
        state: &mut State,
        formed: &Formed,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        let nz = state.n_zones();
        let a = &formed.a;
        if let Some(c) = &self.composer {
            self.last_burn = c.advance::<P>(state, a, dt, work)?;
            return Ok(());
        }
        if a.iter().all(|v| *v == 0.0) {
            if let Some(slot) = &self.mix_flux {
                if let Ok(mut g) = slot.lock() {
                    *g = None;
                }
            }
            return Ok(());
        }
        let (mut lo, mut up) = (vec![0.0; nz], vec![0.0; nz]);
        for k in 0..nz {
            let f = dt / state.dm[k];
            lo[k] = a[k] * f;
            up[k] = a[k + 1] * f;
        }
        let x_before: Option<Vec<Vec<f64>>> =
            self.mix_flux.as_ref().map(|_| {
                (0..state.x.n_species())
                    .map(|s| state.x.species(s).to_vec())
                    .collect()
            });
        let mut cols: Vec<Vec<f64>> = match &x_before {
            Some(xb) => xb.clone(),
            None => (0..state.x.n_species())
                .map(|s| state.x.species(s).to_vec())
                .collect(),
        };
        let mut views: Vec<&mut [f64]> =
            cols.iter_mut().map(Vec::as_mut_slice).collect();
        thomas(&lo, &up, &mut views);
        for (s, col) in cols.iter().enumerate() {
            if let Some(k) = col.iter().position(|v| !v.is_finite()) {
                return Err(EngineError::Component {
                    component: "star-convective-mixing",
                    message: format!("non-finite abundance at zone {k}"),
                });
            }
            state.x.species_mut(s).copy_from_slice(col);
        }
        if let (Some(slot), Some(xb)) = (&self.mix_flux, &x_before) {
            let blocks =
                crate::mix_heat::build_mix_blocks_pure(a, nz, xb, &cols);
            if crate::diag::conv_mix_active() {
                if let Some(he4) = crate::diag::he4_index() {
                    let moved = crate::mix_heat::he_mix_moved_g(
                        &blocks, &state.dm, he4,
                    );
                    crate::diag::set("he_mix_moved_g", format!("{moved:.4e}"));
                }
            }
            if let Ok(mut g) = slot.lock() {
                *g = Some(blocks);
            }
        } else if crate::diag::conv_mix_active() {
            if let (Some(xb), Some(he4)) = (&x_before, crate::diag::he4_index())
            {
                let mut sum = 0.0_f64;
                if let (Some(xa_he), Some(xb_he)) = (cols.get(he4), xb.get(he4))
                {
                    for k in 0..nz {
                        sum += state.dm[k] * (xa_he[k] - xb_he[k]).abs();
                    }
                }
                crate::diag::set(
                    "he_mix_moved_g",
                    format!("{:.4e}", 0.5 * sum),
                );
            }
        }
        Ok(())
    }
    /// The factor on the radiative gradient per face of the last formation
    /// (empty: `1` at every face; `#2225`).
    #[must_use]
    pub fn gradr_face(&self) -> &[f64] {
        &self.gradr_face
    }

    /// Mixing with convection settings `conv`.
    #[must_use]
    pub fn new(conv: Convection) -> Self {
        Self {
            composer: None,
            last_burn: 0.0,
            conv,
            edge: None,
            edge_guard: None,
            edge_acts: None,
            core_h: None,
            edge_record: None,
            remove_singletons: false,
            mixed_faces: None,
            mesh_mix_classes: None,
            mesa_faces: None,
            mesh_grads: None,
            conv_bdys: None,
            face_sig: None,
            face_d: None,
            face_floor_only: None,
            keep_first_pass_d: false,
            sig_term_limit: SIG_TERM_LIMIT,
            sig_limit: SigLimit::default(),
            tdc_start: None,
            alpha_slot: None,
            other_overshoot: None,
            gradt_fraction_slot: None,
            rti_ctl: None,
            rti_eta_slot: None,
            u_mix_classes: None,
            u_conv_cuts: None,
            u_start_shared: None,
            alpha_face: Vec::new(),
            cgrav_rule: None,
            cgrav_face: Vec::new(),
            rotation: None,
            rotation_record: None,
            gradr_face: Vec::new(),
            t_tau_gradr: None,
            mix_flux: None,
            first_pass: None,
            face_log: None,
            core_mass: None,
            env_mass: None,
            conv_mx: None,
            end_classes: None,
            end_mix_diag: None,
            burn_he_conv: None,
            conv_core_gap_dq_limit: 0.0,
            ledoux: None,
            ledoux_unavailable: None,
            calculate_brunt_b: true,
            predictive: None,
            premix: None,
            overshoot: Overshoot::default(),
            species: Vec::new(),
            glitches: None,
            min_d_mix: None,
            t_mix_limit: 0.0,
            prune_bad_cz_min_hp_height: 0.0,
            prune_bad_cz_min_log_eps_nuc: -99.0,
            rotation_hook: None,
            surface_no_mixing: false,
            no_mixing_faces: Vec::new(),
        }
    }

    /// Mixing coupled with burning by `composer` in one implicit solve.
    #[must_use]
    pub fn coupled(
        conv: Convection,
        composer: crate::compose::Composer,
    ) -> Self {
        Self {
            composer: Some(composer),
            last_burn: 0.0,
            conv,
            edge: None,
            edge_guard: None,
            edge_acts: None,
            core_h: None,
            edge_record: None,
            remove_singletons: false,
            mixed_faces: None,
            mesh_mix_classes: None,
            mesa_faces: None,
            mesh_grads: None,
            conv_bdys: None,
            face_sig: None,
            face_d: None,
            face_floor_only: None,
            keep_first_pass_d: false,
            sig_term_limit: SIG_TERM_LIMIT,
            sig_limit: SigLimit::default(),
            tdc_start: None,
            alpha_slot: None,
            other_overshoot: None,
            gradt_fraction_slot: None,
            rti_ctl: None,
            rti_eta_slot: None,
            u_mix_classes: None,
            u_conv_cuts: None,
            u_start_shared: None,
            alpha_face: Vec::new(),
            cgrav_rule: None,
            cgrav_face: Vec::new(),
            rotation: None,
            rotation_record: None,
            gradr_face: Vec::new(),
            t_tau_gradr: None,
            mix_flux: None,
            first_pass: None,
            face_log: None,
            core_mass: None,
            env_mass: None,
            conv_mx: None,
            end_classes: None,
            end_mix_diag: None,
            burn_he_conv: None,
            conv_core_gap_dq_limit: 0.0,
            ledoux: None,
            ledoux_unavailable: None,
            calculate_brunt_b: true,
            predictive: None,
            premix: None,
            overshoot: Overshoot::default(),
            species: Vec::new(),
            glitches: None,
            min_d_mix: None,
            t_mix_limit: 0.0,
            prune_bad_cz_min_hp_height: 0.0,
            prune_bad_cz_min_log_eps_nuc: -99.0,
            rotation_hook: None,
            surface_no_mixing: false,
            no_mixing_faces: Vec::new(),
        }
    }
}

/// Minimum `|Δln n|` shift before adjusting pass-2's density guess at fixed
/// `P, T` for the core-edge prototype.
const EDGE_DENSITY_SHIFT_MIN: f64 = 1e-3;

/// Face quantities the core's overshooting reads ([`crate::edge`]).
struct OverRaw {
    /// Mixing-length coefficient (cm^2/s), before any later stage.
    d: Vec<f64>,
    /// Radius (cm).
    r: Vec<f64>,
    /// `a` per unit coefficient; 0 at the surface.
    per_d: Vec<f64>,
}

impl OverRaw {
    fn new<P: MathPolicy>(state: &State, prof: &[FaceMix<P>]) -> Self {
        let r: Vec<f64> = state.ln_r.iter().map(|v| P::exp(*v)).collect();
        let per_d = (0..r.len())
            .map(|k| {
                if k == 0 {
                    return 0.0;
                }
                let s = FOUR_PI * r[k] * r[k] * prof[k].0;
                s * s / (0.5 * (state.dm[k - 1] + state.dm[k]))
            })
            .collect();
        let d = prof.iter().map(|p| p.1.d_mix.val()).collect();
        Self { d, r, per_d }
    }
}

/// `limit_overshoot_Hp_using_size_of_convection_zone`: the scale height is at
/// most the zone's size over this; 0 without the limit.
fn hp_limit(o: &crate::overshoot::Overshoot, alpha: f64) -> f64 {
    if !o.limit_hp_by_zone {
        0.0
    } else if o.overshoot_alpha > 0.0 {
        o.overshoot_alpha
    } else {
        alpha
    }
}

impl ConvectiveMixing {
    /// Clears any cached `u_flag` mixing classes so stale classes from a
    /// previous step, retry, or mesh can never reach `prepare_u`.
    fn clear_u_mix_classes(&self) {
        if let Some(slot) = &self.u_mix_classes {
            if let Ok(mut v) = slot.lock() {
                v.clear();
            }
        }
    }

    /// Index of hydrogen where [`crate::edge`] sets the core of `state`:
    /// the edge on and hydrogen left at the centre.
    pub(crate) fn edge_hydrogen(&self, state: &State) -> Option<usize> {
        self.edge.as_ref()?;
        let names = self.composer.as_ref()?.net.species.names();
        let i = names.iter().position(|n| *n == "h1")?;
        let x = state.x.species(i);
        (x[x.len() - 1] >= crate::edge::X_MIN).then_some(i)
    }

    /// `ln sum_i X_i (1 + Z_i) / A_i` of each cell (free particles per
    /// baryon of a fully ionized gas); zero without a composer.
    fn ln_particles(&self, state: &State) -> Vec<f64> {
        let nz = state.n_zones();
        let Some(c) = &self.composer else {
            return vec![0.0; nz];
        };
        let (a, z) = (c.net.species.a(), c.net.species.z());
        let mut n = vec![0.0; nz];
        for i in 0..a.len() {
            let w = (1.0 + z[i]) / a[i];
            for (s, x) in n.iter_mut().zip(state.x.species(i)) {
                *s += w * x;
            }
        }
        n.into_iter().map(spyres_math::log).collect()
    }
}

impl Component for ConvectiveMixing {
    fn name(&self) -> &'static str {
        "star-convective-mixing"
    }

    /// The composer's memory ([`crate::compose::Composer::snapshot`]) and,
    /// when [`Self::edge`] is enabled, its [`crate::edge::EdgeMem`].
    fn snapshot(&self) -> Vec<f64> {
        let base = self
            .composer
            .as_ref()
            .map_or_else(Vec::new, crate::compose::Composer::snapshot);
        if let Some(e) = &self.edge {
            let mut w = crate::snap::Writer::default();
            w.vec(&base);
            e.snapshot(&mut w);
            return w.0;
        }
        base
    }

    /// The composer's per-zone memory ([`crate::compose::Composer::on_remesh`])
    /// and any try-local rotational mixing caches.
    fn on_remesh(&mut self) {
        if let Some(c) = &self.composer {
            c.on_remesh();
        }
        if let Some(h) = &self.rotation_hook {
            h.clear_try();
        }
        self.clear_u_mix_classes();
    }

    /// The composer's pass record and trigger state
    /// ([`crate::compose::Composer::on_accept`]) and the first pass's
    /// diffusion coefficients, both keyed by the try's start age and step:
    /// the next step can start at the same age (`#2226`).
    fn on_accept(&mut self, _accepted: &State) {
        if let Some(c) = &self.composer {
            c.on_accept();
            let plain = if c.bdf2_core_h {
                !c.bdf2
            } else {
                matches!(self.edge_acts, Some((_, _, false)))
            };
            if plain {
                c.forget_increments();
            }
        }
        if let Some(e) = &mut self.edge {
            e.accept();
        }
        self.edge_acts = None;
        self.core_h = None;
        self.first_pass = None;
        self.clear_u_mix_classes();
    }

    /// The composer's pass record ([`crate::compose::Composer::on_reject`]),
    /// the first pass's diffusion coefficients, and any try-local rotational
    /// mixing caches: a redo repeats the try at the same `age` and `dt`.
    fn on_reject(&mut self) {
        if let Some(c) = &self.composer {
            c.on_reject();
        }
        if let Some(e) = &mut self.edge {
            e.reject();
        }
        if let Some(h) = &self.rotation_hook {
            h.clear_try();
        }
        self.edge_acts = None;
        self.core_h = None;
        self.first_pass = None;
        self.clear_u_mix_classes();
    }

    fn restore(&mut self, data: &[f64]) -> Result<(), String> {
        self.clear_u_mix_classes();
        if let Some(h) = &self.rotation_hook {
            h.clear_try();
        }
        if let Some(e) = &mut self.edge {
            let mut r = crate::snap::Reader::new(data);
            let base = r.vec()?;
            match &self.composer {
                Some(c) => c.restore(&base)?,
                None if base.is_empty() => {}
                None => {
                    return Err(
                        "mixing without a composer keeps no snapshot".into()
                    );
                }
            }
            e.restore(&mut r)?;
            return r.finish();
        }
        match &self.composer {
            Some(c) => c.restore(data),
            None if data.is_empty() => Ok(()),
            None => Err("mixing without a composer keeps no snapshot".into()),
        }
    }
}

impl<P: MathPolicy> RowContributor<P> for ConvectiveMixing {
    type Scratch = ();
}

/// Solves the implicit-diffusion system (rows below) for each right-hand
/// side in `rhs`, in place. The matrix is a diagonally dominant M-matrix,
/// so elimination needs no pivoting.
fn thomas(lo: &[f64], up: &[f64], rhs: &mut [&mut [f64]]) {
    // Rows are `-lo_k x_{k-1} + (1 + lo_k + up_k) x_k - up_k x_{k+1}` with
    // `lo, up >= 0`. Gaussian elimination keeps the pivot as
    // `piv_k = up_k + ex_k` with the row excess `ex_k = 1 + lo_k ex_{k-1} /
    // piv_{k-1} > 0`, a sum of positive terms, so no cancellation occurs
    // however large the coefficients (fully mixed regions reach
    // `lo ~ 1e27`).
    let n = up.len();
    let mut c = vec![0.0; n];
    let mut d = vec![0.0; n];
    let mut ex_prev = 0.0;
    let mut piv_prev = 1.0;
    for k in 0..n {
        let ex = 1.0 + lo[k] * (ex_prev / piv_prev);
        let piv = up[k] + ex;
        d[k] = 1.0 / piv;
        c[k] = up[k] * d[k];
        ex_prev = ex;
        piv_prev = piv;
    }
    for b in rhs.iter_mut() {
        for k in 0..n {
            let prev = if k == 0 { 0.0 } else { lo[k] * b[k - 1] };
            b[k] = (b[k] + prev) * d[k];
        }
        for k in (0..n.saturating_sub(1)).rev() {
            b[k] += c[k] * b[k + 1];
        }
    }
}

impl ConvectiveMixing {
    /// Whether the try from `state` over `dt` burns at second order; with
    /// element diffusion too, whose own pass calls this before it mixes.
    pub(crate) fn choose_burn_scheme(
        &mut self,
        state: &State,
        products: &StepProducts,
        dt: f64,
    ) {
        if let Some(c) = &mut self.composer {
            if c.bdf2_core_h {
                // A step that adds gas is backward Euler, as without a
                // hydrogen core before (`#2226`), and leaves no increment to the next,
                // unless the core edge acts in it.
                let gas =
                    products.mass_map.as_ref().is_some_and(|m| m.mdot > 0.0);
                // Hydrogen in the centre at the start of the step, read in
                // the try's first pass and held for its later ones.
                #[allow(clippy::float_cmp)]
                let core_h = match self.core_h {
                    Some((age, d, v)) if age == state.age && d == dt => v,
                    _ => c
                        .net
                        .species
                        .names()
                        .iter()
                        .position(|n| *n == "h1")
                        .is_some_and(|i| {
                            crate::edge::centre_has_hydrogen(state.x.species(i))
                        }),
                };
                self.core_h = Some((state.age, dt, core_h));
                c.bdf2 = (core_h || c.bdf2_fuel_heat) && !gas;
                c.edge_in_try = false;
                if !core_h && !c.bdf2_fuel_heat {
                    c.record_scheme("no central hydrogen");
                } else if gas {
                    c.record_scheme("gas added");
                }
            }
        }
        if let Some(r) = &self.edge_record {
            if let Ok(mut g) = r.lock() {
                *g = Some("no hydrogen core");
            }
        }
    }
}

impl<P: MathPolicy> Transport<P> for ConvectiveMixing {
    fn mode(&self) -> TransportMode {
        TransportMode::Split(Corrector::None)
    }

    /// The composer's start states ([`crate::compose::Composer::carry_starts`]).
    fn carry_through_remesh(
        &mut self,
        new_dm: &[f64],
        carry: &mut CarryFn<'_>,
    ) -> Result<(), EngineError> {
        match &self.composer {
            Some(c) => c.carry_starts(new_dm, carry),
            None => Ok(()),
        }
    }

    /// The composer's response corrector
    /// ([`crate::compose::Composer::take_skipped`]).
    fn skip_structure(&mut self) -> bool {
        self.composer
            .as_ref()
            .is_some_and(crate::compose::Composer::take_skipped)
    }

    /// The composer's response corrector
    /// ([`crate::compose::Composer::after_structure`]).
    fn after_structure(
        &mut self,
        trial: &mut State,
    ) -> Result<bool, EngineError> {
        match &self.composer {
            Some(c) => c.after_structure::<P>(trial),
            None => Ok(false),
        }
    }

    fn premix(
        &mut self,
        state: &mut State,
        derived: &Derived,
        dt: f64,
        _work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        ConvectiveMixing::premix::<P>(self, state, derived, dt)
    }

    /// The second half of the step's angular-momentum transport
    /// ([`crate::rotation_hook::RotationHook::second_half`]).
    fn end_try(
        &mut self,
        trial: &mut State,
        dt: f64,
    ) -> Result<(), EngineError> {
        self.omega_second_half::<P>(trial, dt)
    }

    fn split_step(
        &mut self,
        state: &mut State,
        derived: &Derived,
        products: &StepProducts,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        if let Some(c) = &self.composer {
            if c.trigger_skips(state, dt)? {
                return Ok(());
            }
        }
        self.choose_burn_scheme(state, products, dt);
        let mut formed = self.form::<P>(state, derived, dt, work)?;
        if let Some((mean_d_mix, _mean_d_rot)) =
            self.omega_first_half::<P>(state, dt)?
        {
            self.apply_species_d_follow::<P>(
                &mut formed,
                &mean_d_mix,
                state,
                dt,
            )?;
        }
        let before = self
            .edge
            .as_ref()
            .filter(|e| e.later_pass())
            .map(|_| self.ln_particles(state));
        self.apply::<P>(state, &formed, dt, work)?;
        // The structure solve's first guess: density follows the particle
        // number at fixed pressure and temperature where mixing changed it.
        // The first pass's guess is the prediction, which has the trend.
        if let Some(n0) = before {
            let n1 = self.ln_particles(state);
            for (r, (u, v)) in state.ln_rho.iter_mut().zip(n0.iter().zip(&n1)) {
                if (u - v).abs() > EDGE_DENSITY_SHIFT_MIN {
                    *r += u - v;
                }
            }
        }
        Ok(())
    }

    fn estimate(&self) -> EstimatorTerm {
        if self.composer.is_some() {
            EstimatorTerm {
                source: ErrorSource::Burn,
                value: self.last_burn,
            }
        } else {
            EstimatorTerm::zero(ErrorSource::Lag)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{apply_first_pass_hold, limit_sig};
    use crate::mlt::MixClass;

    #[test]
    fn sig_is_capped_at_the_limit_times_the_smaller_cell_mass_over_dt() {
        // Faces 0..=3 of three cells; face 0 is the surface (a = 0).
        let dm = [2.0e30, 1.0e30, 4.0e30];
        let dt = 1e13;
        // Limits: face 1 1e13 * 1e30 / 1e13 = 1e30, face 2 also 1e30.
        let mut a = vec![0.0, 5.0e30, 2.0e29, 0.0];
        limit_sig(&mut a, &dm, dt, 1e13);
        assert_eq!(a, vec![0.0, 1.0e30, 2.0e29, 0.0]);
    }

    #[test]
    fn sig_below_one_everywhere_is_left_alone() {
        // MESA returns before the cap when max(sig) < 1, whatever the cap.
        let mut a = vec![0.0, 0.5, 0.9, 0.0];
        limit_sig(&mut a, &[1.0, 1.0, 1.0], 1e30, 1e13);
        assert_eq!(a, vec![0.0, 0.5, 0.9, 0.0]);
    }

    #[test]
    fn keep_first_pass_hold_restores_classes_with_a_on_same_step() {
        let mut first_pass = None;
        let mut a1 = vec![0.0, 5.0, 0.0];
        let c1 = vec![MixClass::None, MixClass::Convective, MixClass::None];
        let (held1, held_c1) =
            apply_first_pass_hold(&mut first_pass, 100.0, 10.0, &mut a1, &c1);
        assert!(!held1);
        assert!(held_c1.is_none());
        assert_eq!(a1, vec![0.0, 5.0, 0.0]);

        // Pass 2 of the same (age, dt) sees different `a` and `classes`.
        // `c2` itself is NOT mutated (preserves bit-identity when `edge` is
        // off), while `held_c2` returns pass 1's classes for `EdgeMem::apply`.
        let mut a2 = vec![0.0, 0.0, 9.0];
        let c2 =
            vec![MixClass::None, MixClass::Overshoot, MixClass::Convective];
        let (held2, held_c2) =
            apply_first_pass_hold(&mut first_pass, 100.0, 10.0, &mut a2, &c2);
        assert!(held2);
        assert_eq!(a2, vec![0.0, 5.0, 0.0]);
        assert_eq!(
            c2,
            vec![MixClass::None, MixClass::Overshoot, MixClass::Convective]
        );
        assert_eq!(held_c2.as_deref(), Some(c1.as_slice()));

        // A new step updates the stored snapshot instead of restoring step 1.
        let mut a3 = vec![0.0, 2.0, 0.0];
        let c3 = vec![MixClass::None, MixClass::Overshoot, MixClass::None];
        let (held3, held_c3) =
            apply_first_pass_hold(&mut first_pass, 110.0, 10.0, &mut a3, &c3);
        assert!(!held3);
        assert!(held_c3.is_none());
        assert_eq!(a3, vec![0.0, 2.0, 0.0]);
    }

    #[test]
    fn u_conv_cut_uses_start_u_cs_and_trial_q_errors_on_mismatch() {
        use super::{
            Arc, Convection, ConvectiveMixing, Criterion, MixClass, MltOption,
            Mutex, State,
        };
        use spyres_next_engine::micro::Field;
        use spyres_next_num::Exact;

        let make_state_and_derived = |nz: usize, dm: Vec<f64>, u: Vec<f64>| {
            let k_mu: f64 = 1.380_649e-16 / (0.6 * 1.660_539_066_6e-24);
            let ln_rho = vec![0.0_f64; nz];
            let ln_t: Vec<f64> =
                (0..nz).map(|k| 15.0 + 0.05 * k as f64).collect();
            let mut d = super::Derived::default();
            d.eos.ln_p = Field {
                val: (0..nz).map(|k| k_mu.ln() + ln_rho[k] + ln_t[k]).collect(),
                d_ln_rho: vec![1.0; nz],
                d_ln_t: vec![1.0; nz],
            };
            d.eos.e = Field {
                val: (0..nz).map(|k| 1.5 * k_mu * ln_t[k].exp()).collect(),
                d_ln_rho: vec![0.0; nz],
                d_ln_t: (0..nz).map(|k| 1.5 * k_mu * ln_t[k].exp()).collect(),
            };
            d.eos.cp = Field {
                val: vec![2.5 * k_mu; nz],
                d_ln_rho: vec![0.0; nz],
                d_ln_t: vec![0.0; nz],
            };
            d.eos.grad_ad = Field {
                val: vec![0.4; nz],
                d_ln_rho: vec![0.0; nz],
                d_ln_t: vec![0.0; nz],
            };
            d.eos.gamma1 = Field {
                val: vec![5.0 / 3.0; nz],
                d_ln_rho: vec![0.0; nz],
                d_ln_t: vec![0.0; nz],
            };
            d.eos.delta = Field {
                val: vec![1.0; nz],
                d_ln_rho: vec![0.0; nz],
                d_ln_t: vec![0.0; nz],
            };
            d.kap.kap = Field {
                val: vec![10.0; nz],
                d_ln_rho: vec![0.0; nz],
                d_ln_t: vec![0.0; nz],
            };
            d.neu.eps_neu = Field {
                val: vec![0.0; nz],
                d_ln_rho: vec![0.0; nz],
                d_ln_t: vec![0.0; nz],
            };
            d.eos.chi_rho = Field {
                val: vec![1.0; nz],
                d_ln_rho: vec![0.0; nz],
                d_ln_t: vec![0.0; nz],
            };
            d.eos.chi_t = Field {
                val: vec![1.0; nz],
                d_ln_rho: vec![0.0; nz],
                d_ln_t: vec![0.0; nz],
            };
            let cs: Vec<f64> = (0..nz)
                .map(|k| {
                    let rho = spyres_math::exp(ln_rho[k]);
                    let p = spyres_math::exp(d.eos.ln_p.val[k]);
                    (d.eos.gamma1.val[k] * p / rho).sqrt()
                })
                .collect();
            let mut st = State {
                model_number: 1,
                age: 0.0,
                dt: 1.0,
                dm,
                ln_rho,
                ln_t,
                ln_r: (0..nz)
                    .map(|k| (7.0e10 - 0.5e10 * k as f64).ln())
                    .collect(),
                lum: vec![1.0e39; nz],
                x: spyres_next_engine::state::SpeciesMajor::zeros(1, nz),
                vel: None,
                u: Some(u),
                j_rot: None,
                inner: spyres_next_engine::state::InnerBoundary::default(),
                fields: Vec::new(),
            };
            for k in 0..nz {
                st.x.species_mut(0)[k] = 1.0;
            }
            (st, d, cs)
        };

        let conv = Convection {
            alpha: 2.0,
            criterion: Criterion::Schwarzschild,
            schwarzschild_small_d_limit: None,
            henyey_y: crate::mlt::HENYEY_Y,
            henyey_nu: crate::mlt::HENYEY_NU,
            option: MltOption::Henyey,
            zeta_form: crate::mlt::ZetaForm::Identity,
        };
        let mut work = super::CostCounters::default();

        // Loud errors when slot is missing, empty, or wrong length.
        let (st8, d8, cs8) =
            make_state_and_derived(8, vec![1.0e32; 8], vec![0.0; 8]);
        let mut m_unwired = ConvectiveMixing::new(conv);
        m_unwired.species = vec![(1.0, 1.0)];
        m_unwired.u_conv_cuts = Some(crate::riemann::ConvectionCuts::default());
        assert!(m_unwired.form::<Exact>(&st8, &d8, 1.0, &mut work).is_err());

        let slot = Arc::new(Mutex::new(None));
        m_unwired.u_start_shared = Some(Arc::clone(&slot));
        assert!(m_unwired.form::<Exact>(&st8, &d8, 1.0, &mut work).is_err());

        *slot.lock().expect("lock") = Some((vec![0.0; 7], cs8.clone()));
        assert!(m_unwired.form::<Exact>(&st8, &d8, 1.0, &mut work).is_err());

        // (a) trial != start: trial.u is flat 0, start.u jumps across k=2 so
        // face 2 must be cut using start (u_start, cs_start). With max_q = 0.5,
        // trial's dm shifts q_2 above/below 0.5 to prove q_k comes from trial.
        let mut u_start = vec![0.0_f64; 8];
        u_start[2] = 0.1 * cs8[2];
        *slot.lock().expect("lock") = Some((u_start, cs8));
        let mut m = ConvectiveMixing::new(conv);
        m.species = vec![(1.0, 1.0)];
        m.u_conv_cuts = Some(crate::riemann::ConvectionCuts {
            max_q: 0.5,
            max_abs_du_div_cs: 0.03,
            ..crate::riemann::ConvectionCuts::default()
        });
        m.u_start_shared = Some(Arc::clone(&slot));
        m.u_mix_classes = Some(Arc::new(Mutex::new(Vec::new())));

        // Trial dm gives q_2 = 0.40 <= 0.5 -> face 2 IS cut on start u_start.
        let (st_cut, d_cut, _) = make_state_and_derived(
            8,
            vec![
                3.0e32, 3.0e32, 1.0e32, 1.0e32, 0.5e32, 0.5e32, 0.5e32, 0.5e32,
            ],
            vec![0.0; 8],
        );
        let _ = m
            .form::<Exact>(&st_cut, &d_cut, 1.0, &mut work)
            .expect("cut");
        assert_eq!(
            m.u_mix_classes.as_ref().unwrap().lock().unwrap()[2],
            MixClass::None,
            "start (u, cs) jump with trial q_2 <= max_q must cut face 2 even when trial.u is 0"
        );

        // (c) retry reuses same start slot: trial dm shifts q_2 = 0.70 > 0.5
        // (`turb_info.f90:189` cuts `q(k) > max_q`, so face 2 MUST be cut!).
        let (st_nocut, d_nocut, _) = make_state_and_derived(
            8,
            vec![
                1.5e32, 1.5e32, 1.0e32, 1.0e32, 1.0e32, 1.0e32, 1.5e32, 1.5e32,
            ],
            vec![0.0; 8],
        );
        let _ = m
            .form::<Exact>(&st_nocut, &d_nocut, 0.5, &mut work)
            .expect("retry");
        assert_eq!(
            m.u_mix_classes.as_ref().unwrap().lock().unwrap()[2],
            MixClass::None,
            "retry keeps start (u, cs) while trial q_2 > max_q cuts face 2"
        );

        // Flat start speeds: isolates trial q_k cut (q_2 = 0.40 => Convective,
        // q_2 = 0.70 => None).
        let flat_cs = d8
            .eos
            .ln_p
            .val
            .iter()
            .zip(&st8.ln_rho)
            .zip(&d8.eos.gamma1.val)
            .map(|((ln_p, ln_r), g1)| (g1 * ln_p.exp() / ln_r.exp()).sqrt())
            .collect();
        *slot.lock().expect("lock") = Some((vec![0.0; 8], flat_cs));
        let _ = m
            .form::<Exact>(&st_cut, &d_cut, 1.0, &mut work)
            .expect("flat q<=max_q");
        assert_eq!(
            m.u_mix_classes.as_ref().unwrap().lock().unwrap()[2],
            MixClass::Convective,
            "flat start speeds with trial q_2 = 0.40 <= 0.5 stay convective"
        );
        let _ = m
            .form::<Exact>(&st_nocut, &d_nocut, 1.0, &mut work)
            .expect("flat q>max_q");
        assert_eq!(
            m.u_mix_classes.as_ref().unwrap().lock().unwrap()[2],
            MixClass::None,
            "flat start speeds with trial q_2 = 0.70 > 0.5 are cut by q"
        );

        // (b) step 2 after nz change (8 -> 10): stale step-1 slot MUST error loudly;
        // once updated for step 2 with smooth u_start and q_2 = 0.40 <= 0.5,
        // face 2 stays convective.
        let (st10, d10, cs10) = make_state_and_derived(
            10,
            vec![
                3.0e32, 3.0e32, 1.0e32, 1.0e32, 0.5e32, 0.5e32, 0.25e32,
                0.25e32, 0.25e32, 0.25e32,
            ],
            vec![0.0; 10],
        );
        assert!(
            m.form::<Exact>(&st10, &d10, 1.0, &mut work).is_err(),
            "stale step-1 (u_start, cs_start) of length 8 must error on nz=10"
        );
        *slot.lock().expect("lock") = Some((vec![0.0; 10], cs10));
        let _ = m
            .form::<Exact>(&st10, &d10, 1.0, &mut work)
            .expect("step 2");
        assert_eq!(
            m.u_mix_classes.as_ref().unwrap().lock().unwrap()[2],
            MixClass::Convective,
            "step 2 uses its own smooth (u_start, cs_start), not step 1's"
        );
    }

    #[test]
    fn u_conv_cut_applies_before_mlt_and_cuts_heat_and_element_mixing() {
        use super::{
            Arc, Convection, ConvectiveMixing, Criterion, Glitches, MixClass,
            MltOption, Mutex, State,
        };
        use spyres_next_engine::micro::Field;
        use spyres_next_num::{Exact, Real};

        let nz = 8;
        let k_mu: f64 = 1.380_649e-16 / (0.6 * 1.660_539_066_6e-24);
        let ln_rho = vec![0.0_f64; nz];
        let ln_t: Vec<f64> = (0..nz).map(|k| 15.0 + 0.05 * k as f64).collect();
        let mut d = super::Derived::default();
        d.eos.ln_p = Field {
            val: (0..nz).map(|k| k_mu.ln() + ln_rho[k] + ln_t[k]).collect(),
            d_ln_rho: vec![1.0; nz],
            d_ln_t: vec![1.0; nz],
        };
        d.eos.e = Field {
            val: (0..nz).map(|k| 1.5 * k_mu * ln_t[k].exp()).collect(),
            d_ln_rho: vec![0.0; nz],
            d_ln_t: (0..nz).map(|k| 1.5 * k_mu * ln_t[k].exp()).collect(),
        };
        d.eos.cp = Field {
            val: vec![2.5 * k_mu; nz],
            d_ln_rho: vec![0.0; nz],
            d_ln_t: vec![0.0; nz],
        };
        d.eos.grad_ad = Field {
            val: vec![0.4; nz],
            d_ln_rho: vec![0.0; nz],
            d_ln_t: vec![0.0; nz],
        };
        d.eos.gamma1 = Field {
            val: vec![5.0 / 3.0; nz],
            d_ln_rho: vec![0.0; nz],
            d_ln_t: vec![0.0; nz],
        };
        d.eos.delta = Field {
            val: vec![1.0; nz],
            d_ln_rho: vec![0.0; nz],
            d_ln_t: vec![0.0; nz],
        };
        d.kap.kap = Field {
            val: vec![10.0; nz],
            d_ln_rho: vec![0.0; nz],
            d_ln_t: vec![0.0; nz],
        };
        d.neu.eps_neu = Field {
            val: vec![0.0; nz],
            d_ln_rho: vec![0.0; nz],
            d_ln_t: vec![0.0; nz],
        };
        d.eos.chi_rho = Field {
            val: vec![1.0; nz],
            d_ln_rho: vec![0.0; nz],
            d_ln_t: vec![0.0; nz],
        };
        d.eos.chi_t = Field {
            val: vec![1.0; nz],
            d_ln_rho: vec![0.0; nz],
            d_ln_t: vec![0.0; nz],
        };

        let mut st = State {
            model_number: 1,
            age: 0.0,
            dt: 1.0,
            dm: vec![1.0e32; nz],
            ln_rho,
            ln_t,
            ln_r: (0..nz).map(|k| (7.0e10 - 0.5e10 * k as f64).ln()).collect(),
            lum: vec![1.0e39; nz],
            x: spyres_next_engine::state::SpeciesMajor::zeros(1, nz),
            vel: None,
            u: Some(vec![0.0; nz]),
            j_rot: None,
            inner: spyres_next_engine::state::InnerBoundary::default(),
            fields: Vec::new(),
        };
        for k in 0..nz {
            st.x.species_mut(0)[k] = 1.0;
        }
        // Sound speed at k = 2..4 is ~sqrt((5/3) * k_mu * T) ~ 2.9e7 cm/s.
        // Put |u[2] - u[1]| / cs > 0.03 and |u[4] - u[3]| / cs > 0.03,
        // leaving k = 3 smooth (|du|/cs == 0) between the two cut faces.
        let cs2: f64 =
            ((5.0 / 3.0) * d.eos.ln_p.val[2].exp() / st.ln_rho[2].exp()).sqrt();
        // k=2 (|u2-u1|/cs=0.05) and k=4 (|u4-u5|/cs=0.07) are cut;
        // k=3 has |du|/cs == 0 (lone face between two cut faces);
        // k=6 and k=7 are smooth and remain convective.
        let u = st.u.as_mut().expect("u");
        u[0] = 0.0;
        u[1] = 0.0;
        u[2] = 0.05 * cs2;
        u[3] = 0.05 * cs2;
        u[4] = 0.05 * cs2;
        u[5] = 0.12 * cs2;
        u[6] = 0.12 * cs2;
        u[7] = 0.12 * cs2;

        let conv = Convection {
            alpha: 2.0,
            criterion: Criterion::Schwarzschild,
            schwarzschild_small_d_limit: None,
            henyey_y: crate::mlt::HENYEY_Y,
            henyey_nu: crate::mlt::HENYEY_NU,
            option: MltOption::Henyey,
            zeta_form: crate::mlt::ZetaForm::Identity,
        };
        let mut work = super::CostCounters::default();

        // Control without hydro cut: faces 2, 3, 4 are all convective.
        let mut m_off = ConvectiveMixing::new(conv);
        m_off.species = vec![(1.0, 1.0)];
        m_off.glitches = Some(Glitches::default());
        m_off.face_d = Some(Arc::new(Mutex::new(Vec::new())));
        m_off.u_mix_classes = Some(Arc::new(Mutex::new(Vec::new())));
        let f_off = m_off
            .form::<Exact>(&st, &d, 1.0, &mut work)
            .expect("control form");
        let cls_off = m_off
            .u_mix_classes
            .as_ref()
            .expect("slot")
            .lock()
            .expect("lock")
            .clone();
        let d_off = m_off
            .face_d
            .as_ref()
            .expect("face_d")
            .lock()
            .expect("lock")
            .clone();
        let prof_ref = super::face_profile_cgrav::<Exact>(
            &st,
            &d,
            conv,
            &[],
            Vec::new(),
            (&[], &[], &[], &[]),
        )
        .expect("ref profile");
        let grad_r: Vec<f64> =
            prof_ref.iter().map(|p| p.1.grad_rad.val()).collect();
        assert_eq!(cls_off[2], MixClass::Convective);
        assert_eq!(cls_off[3], MixClass::Convective);
        assert_eq!(cls_off[4], MixClass::Convective);
        assert!(d_off[2] > 0.0);
        assert!(f_off.grad_t[2] < grad_r[2]);

        // With default u_conv_cuts (max_abs_du_div_cs = 0.03):
        // faces 2 and 4 get set_no_mixing before MLT (heat + D_mix = 0),
        // and remove_glitches runs after it so lone face 3 is cleared too.
        let cs_start: Vec<f64> = (0..nz)
            .map(|k| {
                let rho = spyres_math::exp(st.ln_rho[k]);
                let p = spyres_math::exp(d.eos.ln_p.val[k]);
                (d.eos.gamma1.val[k] * p / rho).sqrt()
            })
            .collect();
        let mut m_on = ConvectiveMixing::new(conv);
        m_on.species = vec![(1.0, 1.0)];
        m_on.glitches = Some(Glitches::default());
        m_on.u_conv_cuts = Some(crate::riemann::ConvectionCuts::default());
        m_on.u_start_shared = Some(Arc::new(Mutex::new(Some((
            st.u.clone().expect("u"),
            cs_start,
        )))));
        m_on.face_d = Some(Arc::new(Mutex::new(Vec::new())));
        m_on.u_mix_classes = Some(Arc::new(Mutex::new(Vec::new())));
        let f_on = m_on
            .form::<Exact>(&st, &d, 1.0, &mut work)
            .expect("cut form");
        let cls_on = m_on
            .u_mix_classes
            .as_ref()
            .expect("slot")
            .lock()
            .expect("lock")
            .clone();
        let d_on = m_on
            .face_d
            .as_ref()
            .expect("face_d")
            .lock()
            .expect("lock")
            .clone();
        assert_eq!(cls_on[2], MixClass::None);
        assert_eq!(cls_on[4], MixClass::None);
        assert_eq!(d_on[2], 0.0, "cut face element mixing D_mix must be 0");
        assert_eq!(d_on[4], 0.0, "cut face element mixing D_mix must be 0");
        assert_eq!(
            f_on.grad_t[2], grad_r[2],
            "cut face heat must take gradT = gradr"
        );
        assert_eq!(
            cls_on[3], MixClass::None,
            "singleton face between cut faces must be cleared by mixing_table after set_no_mixing"
        );
        assert_eq!(d_on[3], 0.0);
        assert_eq!(f_on.grad_t[3], grad_r[3]);
        assert_eq!(
            cls_on[6],
            MixClass::Convective,
            "smooth multi-face region must stay convective"
        );
        assert!(d_on[6] > 0.0);
    }
}

/// Saves `(a, classes)` on pass 1 of `(age, dt)`. On later passes of the same
/// `(age, dt)`, restores `a` and returns pass 1's `classes` without mutating
/// the caller's `classes` slice, keeping the `edge`-off default path
/// bit-identical to before while giving `EdgeMem::apply` same-pass classes.
fn apply_first_pass_hold(
    first_pass: &mut Option<(f64, f64, Vec<f64>, Vec<MixClass>)>,
    age: f64,
    dt: f64,
    a: &mut Vec<f64>,
    classes: &[MixClass],
) -> (bool, Option<Vec<MixClass>>) {
    #[allow(clippy::float_cmp)]
    match first_pass {
        Some((prev_age, prev_dt, a0, classes0))
            if *prev_age == age
                && *prev_dt == dt
                && a0.len() == a.len()
                && classes0.len() == classes.len() =>
        {
            a.clone_from(a0);
            (true, Some(classes0.clone()))
        }
        _ => {
            *first_pass = Some((age, dt, a.clone(), classes.to_vec()));
            (false, None)
        }
    }
}
