// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1`'s timestep limits as the step rule (lab, `#2226`).
//!
//! [`MesaLimits`] follows `do_timestep_limits` (`star/private/timestep.f90:
//! 93-381`) on every finished try: each limit writes a ratio into its slot
//! (the change over the step divided by its limit, `0` when at most 1,
//! `check_change`, `timestep.f90:732-766`), in MESA's order; a hard limit
//! that is exceeded retries the try at once with the step times
//! `timestep_factor_for_retries` (`evolve.f90:2222`). The largest ratio
//! (the first in slot order on a tie, Fortran's `maxloc`) goes through the
//! low-pass controller (`filter_dt_next`, `timestep.f90:2362-2424`), then
//! the growth and decrease factors (`timestep.f90:334-365`), and
//! `force_timestep`, the largest step and the hold after a retry
//! (`timestep_controller`, `timestep.f90:39-90`; `evolve.f90:2051-2075,
//! 2266-2275`). The result is pushed as a rail cap: a controller that
//! proposes no step of its own then takes exactly MESA's step, and the
//! engine's own estimates only report or veto.
//!
//! Slots are MESA's `Tlim_*` numbers (`star_data/public/
//! star_data_def.inc:43-104`), with two upstream collisions:
//! `Tlim_lg_XSi_cntr` is defined as `Tlim_lg_XC_cntr + 1`, the slot of
//! `Tlim_lg_XNe_cntr`, which moves `Tlim_XH_cntr` onto `Tlim_lg_XO_cntr`.
//! A later check that writes a shared slot replaces the earlier one's
//! ratio, and the label shown is the later name (`star_private_def.f90:
//! 276-280`). Both are reproduced, so that the limiting reason of each step
//! can be compared with the frozen engine's.
//!
//! Evaluated as in `timestep.f90` (routine lines at each check):
//! `varcontrol` and its hard maximum; `check_dX` for every
//! `dX_limit_species(i)`; `dL_div_L`; the whole-star `lgRho`, `lgT`, `lgR`
//! changes; `lgTeff`; centre `lgRho` and `lgT`; `lgT_max` and
//! `lgT_max_at_high_T`; `Ye` at high `T`; centre `dX/X`; centre `lg X` and
//! `X` of H, He, C, Ne, O and Si; star mass; surface `lgL`; the HR step;
//! `dX_nuc_drop`; and the hard limits of all of these.
//!
//! Not evaluated ([`MesaLimitControls::entries`] gives each control's
//! class): limits whose quantity is not passed to the rule, and every
//! other control of `timestep.f90` away from its default, are refused
//! ([`MesaLimitControls::finish`]); the solver and energy limits are left
//! out by decision (`#2226`; the run record names them and reports the
//! relative energy error beside its limits); the split burn's step limits
//! (`burn_steps_limit`, `burn_steps_hard_limit`) are evaluated on the
//! burn's record ([`MesaLimits::with_op_split`]), and a try that holds a
//! truncated burn is always retried (`#2348`);
//! the `lgL` category limits (`check_lgL`, for H, He, metals,
//! photodisintegration and all burning) read the burning powers of the
//! try, which the structure solve passes on (approximation 5).
//!
//! Approximations, named so that nobody mistakes the rule for an exact
//! copy:
//! 1. `D_mix` (which cells `check_dX` skips, and the mixing boundaries) is
//!    the mixing of the try's split transport stage; MESA uses the new
//!    model's. Boundary positions are face positions (no `cz_bdy_dq`).
//! 2. `L_nuc / L_phot` in the `only_after_near_zams` gates is `sum dm
//!    eps_nuc / L_surf` at the try's last Newton iterate (written by the
//!    structure solve, [`MesaLimits::with_lnuc_div_l`]); MESA's is the new
//!    model's, after the last correction.
//! 3. `Teff` and `L_phot` are MESA's (`set_phot_info`,
//!    `star_utils.f90:1094-1110`): at the outer face, and at the
//!    photosphere inside the model when `tau_factor < 1`
//!    ([`MesaLimits::with_phot_teff`]). At the outer face `Teff` leaves out
//!    MESA's floor `max(1, L)` (erg s^-1), which binds only below 1 erg
//!    s^-1. The start state's values are formed at the `tau_factor` of the
//!    try, where MESA keeps those of the step before (they differ only on
//!    a step after a change of `tau_factor`).
//! 4. `dX_nuc_drop` reads the mixing coefficients the step mixed with
//!    (MESA's start-of-step `sig`, here those of the try's split transport
//!    stage, as in approximation 1) and `dxdt_nuc` of the network at the
//!    new model ([`MesaLimits::with_nuc_drop`]); in a cell the split burn
//!    burned it takes the burn's mean rate, as MESA does
//!    (`struct_burn_mix.f90:1132-1134`). The rates are evaluated
//!    only when the actual drops, an upper bound on MESA's drop, exceed a
//!    limit, and then only in cells whose actual drop can still set the
//!    largest one; below that the verdict is the same.
//! 5. The burning powers of `check_lgL` (`power_h_burn`, ...) are those of
//!    the try's last Newton iterate ([`MesaLimits::with_burn_powers`]), as
//!    in approximation 2; `power_nuc_burn` sums the network's `eps_nuc`
//!    in every cell (MESA takes the split burn's mean `eps_nuc` in cells
//!    hotter than `op_split_burn_min_T`). The old powers are those of the
//!    last accepted try. On the first step MESA evaluates only
//!    `varcontrol` (`doing_first_model_of_run`, `timestep.f90:130`), so
//!    the `-1` that a loaded model holds in `power_*_burn` (`init.f90:
//!    375-379`; `finish_load_model` calls `do_report`, which does not call
//!    `set_power_info`, `read_model.f90:198`) is never read: the first
//!    step's own powers (`set_power_info`, `evolve.f90:715`) become the
//!    old ones of the second (`new_generation`, `evolve_support.f90:
//!    95-99`), as the first accepted try's do here.

mod controls;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_engine::time::{LimitVerdict, RailLimit, TimestepLimits};
use spyres_next_engine::Component;
use spyres_next_num::{Exact, MathPolicy};

pub use controls::{
    LimitClaim, LimitClass, LimitEntry, MesaLimitControls, MesaValue, MAX_DX,
};

use crate::consts::{FOUR_PI, G, L_SUN, M_SUN, SIGMA_SB, YEAR};
use crate::species::{Species, StarNetwork};

const LN10: f64 = crate::consts::LN10;

/// MESA's `Tlim_*` slot numbers (1-based, `star_data_def.inc:43-104`).
#[allow(missing_docs)]
pub mod tlim {
    pub const STRUC: usize = 1;
    pub const MAX_TIMESTEP_FACTOR: usize = 2;
    pub const MIN_TIMESTEP_FACTOR: usize = 3;
    pub const SOLVER: usize = 4;
    pub const NUM_BURN_STEPS: usize = 5;
    pub const NUM_DIFF_SOLVER_STEPS: usize = 6;
    pub const DX: usize = 7;
    pub const DX_DIV_X: usize = 8;
    pub const DL_DIV_L: usize = 9;
    pub const DLGP: usize = 10;
    pub const DLGRHO: usize = 11;
    pub const DLGE: usize = 12;
    pub const DLGT: usize = 13;
    pub const DLGR: usize = 14;
    pub const DLGL_NUC_CAT: usize = 15;
    pub const DLGL_H: usize = 16;
    pub const DLGL_HE: usize = 17;
    pub const DLGL_Z: usize = 18;
    pub const DLGL_NUC: usize = 19;
    pub const DLGTEFF: usize = 20;
    pub const DLGRHO_CNTR: usize = 21;
    pub const DLGP_CNTR: usize = 22;
    pub const DLGT_CNTR: usize = 23;
    pub const DLGT_MAX: usize = 24;
    pub const DLGT_MAX_AT_HIGH_T: usize = 25;
    pub const LG_XH_CNTR: usize = 26;
    pub const DMSTAR: usize = 27;
    pub const DT_DIV_DT_CELL_COLLAPSE: usize = 28;
    pub const DT_DIV_MIN_DR_DIV_CS: usize = 29;
    pub const LGL: usize = 30;
    pub const FORCE_TIMESTEP: usize = 31;
    pub const MAX_TIMESTEP: usize = 32;
    pub const TIMESTEP_HOLD: usize = 33;
    pub const DX_DIV_X_CNTR: usize = 34;
    pub const LG_XHE_CNTR: usize = 35;
    pub const LG_XC_CNTR: usize = 36;
    pub const LG_XNE_CNTR: usize = 37;
    pub const LG_XO_CNTR: usize = 38;
    /// Upstream: `Tlim_lg_XC_cntr + 1`, the slot of `LG_XNE_CNTR`.
    pub const LG_XSI_CNTR: usize = LG_XC_CNTR + 1;
    /// Upstream: `Tlim_lg_XSi_cntr + 1`, the slot of `LG_XO_CNTR`.
    pub const XH_CNTR: usize = LG_XSI_CNTR + 1;
    pub const XHE_CNTR: usize = XH_CNTR + 1;
    pub const XC_CNTR: usize = XHE_CNTR + 1;
    pub const XNE_CNTR: usize = XC_CNTR + 1;
    pub const XO_CNTR: usize = XNE_CNTR + 1;
    pub const XSI_CNTR: usize = XO_CNTR + 1;
    pub const DX_NUC_DROP: usize = XSI_CNTR + 1;
    pub const NEG_X: usize = DX_NUC_DROP + 1;
    pub const BAD_XSUM: usize = NEG_X + 1;
    pub const DLGL_POWER_PHOTO: usize = BAD_XSUM + 1;
    pub const DELTA_HR: usize = DLGL_POWER_PHOTO + 1;
    pub const DLOG_EPS_NUC: usize = DELTA_HR + 1;
    pub const NUM_DIFF_SOLVER_ITERS: usize = DLOG_EPS_NUC + 1;
    pub const DEL_MDOT: usize = NUM_DIFF_SOLVER_ITERS + 1;
    pub const ADJUST_J_Q: usize = DEL_MDOT + 1;
    pub const DELTA_YE_HIGHT: usize = ADJUST_J_Q + 1;
    pub const ERROR_IN_ENERGY_CONSERVATION: usize = DELTA_YE_HIGHT + 1;
    pub const RETRY: usize = ERROR_IN_ENERGY_CONSERVATION + 1;
    pub const BINARY: usize = RETRY + 1;
    pub const ERROR_OTHER: usize = BINARY + 1;
    pub const OTHER_TIMESTEP_LIMIT: usize = ERROR_OTHER + 1;
    /// `numTlim`.
    pub const NUM: usize = OTHER_TIMESTEP_LIMIT;
}

/// `dt_why_str` (`star_private_def.f90:240-300`) in MESA's assignment
/// order, so that a shared slot keeps the later label.
const WHY: &[(usize, &str)] = &[
    (tlim::STRUC, "varcontrol"),
    (tlim::MAX_TIMESTEP_FACTOR, "max increase"),
    (tlim::MIN_TIMESTEP_FACTOR, "max decrease"),
    (tlim::SOLVER, "solver"),
    (tlim::NUM_BURN_STEPS, "burn steps"),
    (tlim::NUM_DIFF_SOLVER_STEPS, "diff steps"),
    (tlim::NUM_DIFF_SOLVER_ITERS, "diff iters"),
    (tlim::DX, "dX"),
    (tlim::DX_DIV_X, "dX/X"),
    (tlim::DL_DIV_L, "dL/L"),
    (tlim::DLGP, "lgP"),
    (tlim::DLGRHO, "lgRho"),
    (tlim::DLGT, "lgT"),
    (tlim::DLGE, "lgE"),
    (tlim::DLGR, "lgR"),
    (tlim::DLGL_NUC_CAT, "Lnuc_cat"),
    (tlim::DLGL_H, "Lnuc_H"),
    (tlim::DLGL_HE, "Lnuc_He"),
    (tlim::DLGL_Z, "Lnuc_z"),
    (tlim::DLGL_NUC, "Lnuc"),
    (tlim::DLGTEFF, "lgTeff"),
    (tlim::DLGRHO_CNTR, "lgRho_cntr"),
    (tlim::DLGT_MAX, "lgT_max"),
    (tlim::DLGT_MAX_AT_HIGH_T, "lgT_max_hi_T"),
    (tlim::DLGT_CNTR, "lgT_cntr"),
    (tlim::DLGP_CNTR, "lgP_cntr"),
    (tlim::DLOG_EPS_NUC, "log_eps_nuc"),
    (tlim::LG_XH_CNTR, "lg_XH_cntr"),
    (tlim::DMSTAR, "delta_mstar"),
    (tlim::DT_DIV_DT_CELL_COLLAPSE, "dt_collapse"),
    (tlim::DT_DIV_MIN_DR_DIV_CS, "min_dr_div_cs"),
    (tlim::LGL, "lgL"),
    (tlim::FORCE_TIMESTEP, "force_dt"),
    (tlim::MAX_TIMESTEP, "max_dt"),
    (tlim::TIMESTEP_HOLD, "hold"),
    (tlim::DX_NUC_DROP, "dX_nuc"),
    (tlim::DX_DIV_X_CNTR, "dX_div_X_cntr"),
    (tlim::LG_XHE_CNTR, "lg_XHe_cntr"),
    (tlim::LG_XC_CNTR, "lg_XC_cntr"),
    (tlim::LG_XNE_CNTR, "lg_XNe_cntr"),
    (tlim::LG_XO_CNTR, "lg_XO_cntr"),
    (tlim::LG_XSI_CNTR, "lg_XSi_cntr"),
    (tlim::XH_CNTR, "XH_cntr"),
    (tlim::XHE_CNTR, "XHe_cntr"),
    (tlim::XC_CNTR, "XC_cntr"),
    (tlim::XNE_CNTR, "XNe_cntr"),
    (tlim::XO_CNTR, "XO_cntr"),
    (tlim::XSI_CNTR, "XSi_cntr"),
    (tlim::NEG_X, "neg_mass_frac"),
    (tlim::BAD_XSUM, "bad_X_sum"),
    (tlim::DLGL_POWER_PHOTO, "lgL_power_phot"),
    (tlim::DELTA_HR, "delta_HR"),
    (tlim::DEL_MDOT, "delta mdot"),
    (tlim::ADJUST_J_Q, "adjust_J_q"),
    (tlim::DELTA_YE_HIGHT, "highT del Ye"),
    (tlim::ERROR_IN_ENERGY_CONSERVATION, "rel_E_err"),
    (tlim::RETRY, "retry"),
    (tlim::BINARY, "binary"),
    (tlim::ERROR_OTHER, "error_other"),
    (tlim::OTHER_TIMESTEP_LIMIT, "other_limit"),
];

/// MESA's label for slot `i` (`dt_why_str(i)`).
#[must_use]
pub fn why_str(i: usize) -> &'static str {
    WHY.iter()
        .rev()
        .find(|(k, _)| *k == i)
        .map_or("", |(_, s)| s)
}

/// MESA's reaction categories (`chem_def.f90:414-439`), zero-based.
const IPP: usize = 0;
const ICNO: usize = 1;
const I3ALF: usize = 2;
const IPHOTO: usize = 20;

/// The burning powers of a model (Lsun), MESA's `power_nuc_burn`,
/// `power_h_burn`, `power_he_burn`, `power_z_burn` and `power_photo`
/// (`report.f90:76-101`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurnPowers {
    /// `sum dm eps_nuc / Lsun`.
    pub nuc: f64,
    /// The `pp` and `cno` categories.
    pub h: f64,
    /// The triple-alpha category.
    pub he: f64,
    /// `nuc - (h + he)`.
    pub z: f64,
    /// The photodisintegration category.
    pub photo: f64,
}

impl BurnPowers {
    /// Not written yet.
    pub const UNSET: Self = Self {
        nuc: f64::NAN,
        h: f64::NAN,
        he: f64::NAN,
        z: f64::NAN,
        photo: f64::NAN,
    };

    /// The powers of cells of mass `dm` (g) with `eps_nuc` (erg g^-1
    /// s^-1) and the category powers `eps_cats`
    /// ([`spyres_next_engine::micro::NUM_EPS_CATEGORIES`] per cell, cell
    /// major), summed in `set_power_info`'s order; `None` when the
    /// lengths disagree.
    #[must_use]
    pub fn of(dm: &[f64], eps_nuc: &[f64], eps_cats: &[f64]) -> Option<Self> {
        use spyres_next_engine::micro::NUM_EPS_CATEGORIES as N;
        let nz = dm.len();
        if eps_nuc.len() != nz || eps_cats.len() != N * nz {
            return None;
        }
        let cat = |j: usize| {
            let mut s = 0.0;
            for (k, m) in dm.iter().enumerate() {
                s += m * eps_cats[k * N + j];
            }
            s / L_SUN
        };
        let mut nuc = 0.0;
        for (m, e) in dm.iter().zip(eps_nuc) {
            nuc += e * m;
        }
        let nuc = nuc / L_SUN;
        let (h, he) = (cat(IPP) + cat(ICNO), cat(I3ALF));
        Some(Self {
            nuc,
            h,
            he,
            z: nuc - (h + he),
            photo: cat(IPHOTO),
        })
    }

    /// Whether every power is finite.
    fn is_finite(&self) -> bool {
        [self.nuc, self.h, self.he, self.z, self.photo]
            .iter()
            .all(|v| v.is_finite())
    }
}

/// A slot for the burning powers of each try, shared by the structure
/// solve (writer) and [`MesaLimits`] (reader) of one engine; `None` when
/// the limits are off. [`BurnPowers::UNSET`] until the first network
/// evaluation.
pub type PowerSlot = Arc<Mutex<BurnPowers>>;

/// A [`PowerSlot`] when `on`.
#[must_use]
pub fn power_slot(on: bool) -> Option<PowerSlot> {
    on.then(|| Arc::new(Mutex::new(BurnPowers::UNSET)))
}

/// Which `check_lgL` (`timestep.f90:989-1095`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Burn {
    H,
    He,
    Z,
    Photo,
    Nuc,
}

/// `eps_nuc` (erg g^-1 s^-1) and pressure scale height `H_P` (cm) per cell
/// (`nz`, surface first) of the last network evaluation, for
/// `check_dlog_eps_nuc_change`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EpsNucSnapshot {
    /// `eps_nuc` per cell (erg g^-1 s^-1).
    pub eps_nuc: Vec<f64>,
    /// Pressure scale height `H_P` per cell (cm).
    pub scale_height: Vec<f64>,
}

/// Shared slot filled by the structure solve and read by
/// `check_dlog_eps_nuc_change`.
pub type EpsNucSlot = Arc<Mutex<Option<EpsNucSnapshot>>>;

/// Allocates an [`EpsNucSlot`] when `on` is true.
#[must_use]
pub fn eps_nuc_slot(on: bool) -> Option<EpsNucSlot> {
    on.then(|| Arc::new(Mutex::new(None)))
}

/// A slot for `L_nuc / L_surf` of each try, shared by the structure solve
/// (writer) and [`MesaLimits`] (reader) of one engine; `None` when the
/// limits are off. NaN until the first network evaluation.
#[must_use]
pub fn lnuc_slot(on: bool) -> Option<Arc<AtomicU64>> {
    on.then(|| Arc::new(AtomicU64::new(f64::NAN.to_bits())))
}

/// The sound speeds of a try with the cell velocity `u` (cm s^-1, cells
/// surface first): MESA's `csound` of the solved trial and `csound_start`,
/// which `set_abs_du_div_cs` and `min_dr_div_cs` read
/// (`star/private/star_utils.f90:1268-1325, 1488-1541`). Written by the
/// structure at the end of each try, after the trial's microphysics is
/// refreshed, as MESA's are by `set_hydro_vars` before the limits.
#[derive(Debug, Clone, Default)]
pub struct Sound {
    /// `sqrt(gamma1 P / rho)` of the trial.
    pub cs: Vec<f64>,
    /// The same at the start of the step.
    pub cs_start: Vec<f64>,
    /// `gamma1` of the trial, read by [`DynamicalCap`].
    pub gamma1: Vec<f64>,
}

/// A cap on the step in a dynamically unstable star (departure from MESA,
/// which has no such limit; `#2225`). While the pressure-weighted mean of
/// `gamma1 - 4/3` is below `gamma_threshold`, the next step is at most
/// `factor` dynamical times. An implicit step longer than the growth time
/// of the instability can hide it or reverse its sign.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicalCap {
    /// Largest step in dynamical times (`> 0`).
    pub factor: f64,
    /// The mean of `gamma1 - 4/3` below which the cap acts. A mean below 0
    /// is sufficient for instability, not necessary: it is the trial
    /// function of uniform contraction.
    pub gamma_threshold: f64,
}

impl Default for DynamicalCap {
    fn default() -> Self {
        Self {
            factor: 3.0,
            gamma_threshold: 1e-3,
        }
    }
}

/// Count and model range of accepted steps capped by [`DynamicalCap`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DynamicalCapStats {
    /// Accepted steps where [`DynamicalCap`] selected the next timestep.
    pub count: u64,
    /// Earliest accepted model number capped by [`DynamicalCap`].
    pub first_model: Option<u64>,
    /// Latest accepted model number capped by [`DynamicalCap`].
    pub last_model: Option<u64>,
}

impl DynamicalCapStats {
    /// Records one accepted step capped by [`DynamicalCap`].
    pub fn record(&mut self, model: u64) {
        self.count += 1;
        self.first_model =
            Some(self.first_model.map_or(model, |m| m.min(model)));
        self.last_model = Some(self.last_model.map_or(model, |m| m.max(model)));
    }

    /// Combines another count and model range into `self`.
    pub fn merge(&mut self, other: Self) {
        if other.count == 0 {
            return;
        }
        self.count += other.count;
        if let Some(m) = other.first_model {
            self.first_model =
                Some(self.first_model.map_or(m, |cur| cur.min(m)));
        }
        if let Some(m) = other.last_model {
            self.last_model = Some(self.last_model.map_or(m, |cur| cur.max(m)));
        }
    }
}

/// The pressure-weighted mean of `gamma1 - 4/3` and the dynamical time
/// `(G rho_mean)^(-1/2)` (s) of the same cells, `rho_mean` being the mean of
/// `m / (4/3 pi r^3)` with the same weight `(P / rho) dm`, which lies in the
/// hot core and needs no choice of a core boundary. Cells surface first:
/// mass `dm` (g), outer radius `ln_r` (ln cm), sound speed `cs`
/// (cm s^-1, `P / rho = cs^2 / gamma1`), and `m_center` (g) inside.
///
/// # Errors
///
/// When the lengths differ or a sum is not finite and positive.
pub fn dynamical_state(
    dm: &[f64],
    ln_r: &[f64],
    cs: &[f64],
    gamma1: &[f64],
    m_center: f64,
) -> Result<(f64, f64), String> {
    let nz = dm.len();
    if nz == 0 || ln_r.len() != nz || cs.len() != nz || gamma1.len() != nz {
        return Err(format!(
            "dynamical cap: {nz} cells, {} radii, {} sound speeds, {} gamma1",
            ln_r.len(),
            cs.len(),
            gamma1.len()
        ));
    }
    let m = crate::physics::face_masses(dm);
    let (mut norm, mut gam, mut den) = (0.0_f64, 0.0_f64, 0.0_f64);
    for k in 0..nz {
        let w = cs[k] * cs[k] / gamma1[k] * dm[k];
        let r3 = Exact::exp(3.0 * ln_r[k]);
        norm += w;
        gam += (gamma1[k] - 4.0 / 3.0) * w;
        den += (m[k] + m_center) / (4.0 / 3.0 * std::f64::consts::PI * r3) * w;
    }
    let (mean, rho) = (gam / norm, den / norm);
    if !(mean.is_finite() && rho.is_finite() && rho > 0.0) {
        return Err(format!(
            "dynamical cap: gamma1 mean {mean}, mean density {rho}"
        ));
    }
    Ok((mean, 1.0 / (rho * G).sqrt()))
}

/// A shared [`Sound`].
pub type SoundSlot = Arc<Mutex<Sound>>;

/// MESA's `abs_du_plus_cs` and `abs_du_div_cs` with the cell velocity
/// (`set_abs_du_div_cs`, `star/private/star_utils.f90:1290-1317`), cells
/// surface first, for `u_start` and the sound speeds `cs` and `cs_start`
/// (all of `nz >= 3` cells), with MESA's three in-place smoothing passes of
/// `abs_du_div_cs`.
#[must_use]
pub fn abs_du_div_cs(
    u_start: &[f64],
    cs: &[f64],
    cs_start: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let nz = u_start.len();
    let mut plus = vec![0.0; nz];
    let mut div = vec![0.0; nz];
    for i in 1..nz - 1 {
        let du = (u_start[i] - u_start[i + 1])
            .abs()
            .max((u_start[i] - u_start[i - 1]).abs());
        let lo = i.saturating_sub(5);
        let hi = (i + 5).min(nz - 1);
        let c = cs[lo..=hi]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        plus[i] = du + c;
        div[i] = du / c;
    }
    let du = (u_start[nz - 1] - u_start[nz - 2]).abs();
    plus[nz - 1] = du + cs_start[nz - 1];
    div[nz - 1] = du / cs_start[nz - 1];
    let du = (u_start[1] - u_start[2]).abs();
    plus[1] = du + cs_start[1];
    div[1] = du / cs_start[1];
    plus[0] = plus[1];
    div[0] = div[1];
    for _ in 0..3 {
        for i in 1..nz - 1 {
            div[i] = (div[i - 1] + div[i] + div[i + 1]) / 3.0;
        }
    }
    (plus, div)
}

/// MESA's `abs_du_plus_cs` and `abs_du_div_cs` with the face velocity
/// (`set_abs_du_div_cs`, `star/private/star_utils.f90:1276-1290`), faces
/// surface first, for `v_start` and the sound speeds `cs` of the cells
/// (all of `nz >= 3` cells), with the same smoothing passes.
#[must_use]
pub fn abs_dv_div_cs(v_start: &[f64], cs: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let nz = v_start.len();
    let mut plus = vec![0.0; nz];
    let mut div = vec![0.0; nz];
    for i in 1..nz {
        let dv = (v_start[i] - v_start[i - 1]).abs();
        let c = cs[i.saturating_sub(5)..=(i + 5).min(nz - 1)]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        plus[i] = dv + c;
        div[i] = dv / c;
    }
    plus[0] = plus[1];
    div[0] = div[1];
    for _ in 0..3 {
        for i in 1..nz - 1 {
            div[i] = (div[i - 1] + div[i] + div[i + 1]) / 3.0;
        }
    }
    (plus, div)
}

/// A slot for the central EOS pressure `ln P` (dyn cm^-2) of each try,
/// shared by the structure solve (writer) and [`MesaLimits`] (reader) of
/// one engine; `None` when the limits are off. NaN until written.
#[must_use]
pub fn ln_p_cntr_slot(on: bool) -> Option<Arc<AtomicU64>> {
    on.then(|| Arc::new(AtomicU64::new(f64::NAN.to_bits())))
}

/// One check's result: no write to its slot, a ratio, a retry or a stop.
#[derive(Debug, Clone, PartialEq)]
enum Ck {
    Skip,
    Set(f64),
    Retry(String),
    Stop(String),
}

/// The outcome of [`MesaLimits::evaluate`].
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// Every slot's ratio (`tlim::NUM + 1` entries, index 0 unused).
    Ratios(Vec<f64>),
    /// A hard limit was exceeded: MESA's `retry_message`.
    Retry(String),
    /// A limit cannot be evaluated on this try.
    Stop(String),
}

/// Outcome of MESA's `check_rel_error_in_energy` (`timestep.f90:2023-2043`).
#[derive(Debug, Clone, PartialEq)]
pub enum RelEnergyVerdict {
    /// Skipped (`doing_relax` or limit disabled).
    Skip,
    /// Error is within `limit_for_rel_error_in_energy_conservation`.
    WithinLimit,
    /// Above soft limit: next step should shrink by `dt / ratio` (`ratio > 1`).
    LimitRatio(f64),
    /// Above hard limit: retry the step with a shorter `dt`.
    Retry(&'static str),
    /// Non-finite error: stop with this message.
    Stop(String),
}

/// Evaluates MESA's `check_rel_error_in_energy` (`timestep.f90:2023-2043`)
/// against `rel_error = abs(error_in_energy_conservation / total_energy_end)`.
#[must_use]
pub fn check_rel_error_in_energy(
    rel_error: f64,
    limit: f64,
    hard_limit: f64,
    doing_relax: bool,
    skip_hard_limit: bool,
) -> RelEnergyVerdict {
    if doing_relax {
        return RelEnergyVerdict::Skip;
    }
    match check_change(
        rel_error,
        limit,
        hard_limit,
        1.0,
        skip_hard_limit,
        "hard_limit_for_rel_error_in_energy_conservation",
    ) {
        Ck::Skip => RelEnergyVerdict::Skip,
        Ck::Set(r) if r > 1.0 => RelEnergyVerdict::LimitRatio(r),
        Ck::Set(_) => RelEnergyVerdict::WithinLimit,
        Ck::Retry(_) => RelEnergyVerdict::Retry(
            "hard_limit_for_rel_error_in_energy_conservation",
        ),
        Ck::Stop(msg) => RelEnergyVerdict::Stop(msg),
    }
}

/// `check_change` (`timestep.f90:732-766`).
fn check_change(
    delta: f64,
    lim: f64,
    hard: f64,
    coeff: f64,
    skip_hard: bool,
    msg: &str,
) -> Ck {
    if !delta.is_finite() {
        return Ck::Stop(format!("{msg}: change {delta}"));
    }
    let abs = delta.abs();
    let lim = lim * coeff;
    let hard = hard * coeff;
    if hard > 0.0 && abs > hard && !skip_hard {
        return Ck::Retry(format!("{msg} hard limit"));
    }
    if lim <= 0.0 {
        return Ck::Skip;
    }
    let r = abs / lim;
    Ck::Set(if r <= 1.0 { 0.0 } else { r })
}

/// `check_change` without hard limits: the ratio `|delta| / (lim *
/// coeff)`, `0` when at most 1 or when the limit is off.
#[must_use]
pub fn change(delta: f64, lim: f64, coeff: f64) -> f64 {
    match check_change(delta, lim, -1.0, coeff, true, "") {
        Ck::Set(r) => r,
        _ => 0.0,
    }
}

/// For checks that set their ratio to `0` before any test (MESA writes the
/// slot even when it returns early): a skip becomes a zero.
fn zero_first(ck: Ck) -> Ck {
    match ck {
        Ck::Skip => Ck::Set(0.0),
        other => other,
    }
}

/// `safe_log10`: `log10(max(1d-99, x))`.
fn safe_log10(x: f64) -> f64 {
    Exact::log10(x.max(1e-99))
}

/// `eval_varcontrol` (`timestep.f90:2294-2359`) over `ln rho`, `ln T`,
/// `ln r` (MESA's hydro order, luminosity excluded), cells surface first.
/// The `k = nz-1` term that upstream computes and does not add is left
/// out here too.
#[must_use]
pub fn varcontrol(old: &State, new: &State) -> f64 {
    let nz = old.n_zones();
    if nz < 5 {
        return 0.0;
    }
    let mut sumvar = 0.0;
    let mut sumscales = 0.0;
    let mut nterms = 0usize;
    for (j, (xo, xn)) in [
        (&old.ln_rho, &new.ln_rho),
        (&old.ln_t, &new.ln_t),
        (&old.ln_r, &new.ln_r),
    ]
    .into_iter()
    .enumerate()
    {
        nterms += nz;
        let mut s = 0.0;
        // Fortran k = 3..nz-2 (1-based) is 2..=nz-3 here.
        for k in 2..=nz - 3 {
            let a: f64 = xn[k - 2..=k + 2].iter().sum();
            let b: f64 = xo[k - 2..=k + 2].iter().sum();
            s += (a - b).abs() / 5.0;
        }
        s += ((2.0 * xn[0] + xn[1]) - (2.0 * xo[0] + xo[1])).abs() / 3.0
            + ((2.0 * xn[nz - 1] + xn[nz - 2])
                - (2.0 * xo[nz - 1] + xo[nz - 2]))
                .abs()
                / 3.0;
        let a: f64 = xn[0..3].iter().sum();
        let b: f64 = xo[0..3].iter().sum();
        s += (a - b).abs() / 3.0;
        if j == 0 {
            s /= 3.0;
        }
        sumvar += s;
        sumscales += xo[0].abs().max(1.0);
    }
    #[allow(clippy::cast_precision_loss)]
    let n = nterms as f64;
    sumvar / sumscales / n
}

/// `limiter` inside `filter_dt_next` (`timestep.f90:2416-2421`).
/// Uses [`Exact::atan`] (correctly rounded `crlibm`): step sizes decide
/// the evolved state, so a platform `atan` can make runs differ between
/// machines.
fn limiter(x: f64) -> f64 {
    1.0 + 10.0 * Exact::atan((x - 1.0) / 10.0)
}

/// `filter_dt_next` with `order = 1` (`timestep.f90:2362-2424`): the next
/// step after a step `dt` whose largest ratio is `ratio`, given the
/// previous step's `(dt_old, ratio_old)` when the low-pass controller is
/// on.
#[must_use]
pub fn filter_dt_next(dt: f64, ratio: f64, old: Option<(f64, f64)>) -> f64 {
    let r = ratio.max(1e-10);
    match old {
        Some((dt_old, r_old)) if r_old > 0.0 && dt_old > 0.0 => {
            let a = limiter(1.0 / r);
            let b = limiter(1.0 / r_old);
            dt * limiter(
                Exact::pow(a, 0.25)
                    * Exact::pow(b, 0.25)
                    * Exact::pow(dt / dt_old, -0.25),
            )
        }
        _ => dt / r,
    }
}

/// `Teff` at the outer face (approximation 3).
fn teff(s: &State) -> f64 {
    let r = Exact::exp(s.ln_r[0]);
    Exact::pow(s.lum[0] / (FOUR_PI * r * r * SIGMA_SB), 0.25)
}

/// Total mass, the core inside the inner face included (g).
fn mstar(s: &State) -> f64 {
    s.inner.m + s.dm.iter().sum::<f64>()
}

/// The largest `ln T`.
fn ln_t_max(s: &State) -> f64 {
    s.ln_t.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

/// `log_max_temperature`: the largest `log10 T`.
fn lg_t_max(s: &State) -> f64 {
    ln_t_max(s) / LN10
}

/// `D_mix` (`nz`) and the faces the `min_D_mix` floor alone mixed (`nz`),
/// shared with the transport stage.
pub type FloorFaces = (Arc<Mutex<Vec<f64>>>, Arc<Mutex<Vec<bool>>>);

/// A copy of a vector shared with a stage, empty when absent.
fn read_shared<T: Clone>(m: Option<&Arc<Mutex<Vec<T>>>>) -> Vec<T> {
    m.and_then(|m| m.lock().ok().map(|v| v.clone()))
        .unwrap_or_default()
}

/// Everything one try's checks read.
struct Try<'a> {
    s0: &'a State,
    s1: &'a State,
    /// `[(Teff, L_phot)]` (K, erg s^-1) of `[s1, s0]` (approximation 3).
    phot: [(f64, f64); 2],
    /// The try's step (s).
    dt: f64,
    /// Mixed faces (`nz + 1`, surface first), for the mixing boundaries.
    mixed: Vec<bool>,
    /// Faces whose cells `check_dX` skips (`nz + 1`): the mixed faces, or
    /// under `set_min_D_mix` those with `D_mix` above the cut-off.
    skip: Vec<bool>,
    /// `L_nuc / L_phot` of the try (approximation 2), if passed in.
    lnuc_div_l: Option<f64>,
    /// Central `ln P` `(new, old)` (dyn cm^-2) for `check_dlgP_cntr_change`.
    ln_p_cntr: Option<(f64, f64)>,
    /// The try's burning powers (approximation 5), if passed in.
    powers: Option<BurnPowers>,
    /// The last accepted try's, if any.
    powers_old: Option<BurnPowers>,
    skip_hard: bool,
    /// The largest `ln T` of the new model.
    ln_t_max: f64,
    /// `log_max_temperature` of the new model.
    lg_t_max: f64,
}

impl Try<'_> {
    /// Centre `(X, X_old)` of species `j`.
    fn xc(&self, j: usize) -> (f64, f64) {
        let c = self.s1.n_zones() - 1;
        (self.s1.x.get(j, c), self.s0.x.get(j, c))
    }
}

type Check = fn(&MesaLimits, &Try) -> Ck;

/// The single-slot checks after `check_dX`, in `do_timestep_limits` order
/// (`timestep.f90:155-321`).
const CHECKS: &[(usize, Check)] = &[
    (tlim::DL_DIV_L, MesaLimits::dl_div_l),
    (tlim::DLGRHO, MesaLimits::dlg_rho),
    (tlim::DLGT, MesaLimits::dlg_t),
    (tlim::DLGR, MesaLimits::dlg_r),
    (tlim::DLGL_H, |m, t| m.lgl(t, Burn::H)),
    (tlim::DLGL_HE, |m, t| m.lgl(t, Burn::He)),
    (tlim::DLGL_Z, |m, t| m.lgl(t, Burn::Z)),
    (tlim::DLGL_POWER_PHOTO, |m, t| m.lgl(t, Burn::Photo)),
    (tlim::DLGL_NUC, |m, t| m.lgl(t, Burn::Nuc)),
    (tlim::DLGTEFF, MesaLimits::dlg_teff),
    (tlim::DLGRHO_CNTR, MesaLimits::dlg_rho_cntr),
    (tlim::DLGP_CNTR, MesaLimits::dlg_p_cntr),
    (tlim::DLGT_CNTR, MesaLimits::dlg_t_cntr),
    (tlim::DLOG_EPS_NUC, MesaLimits::dlog_eps_nuc),
    (tlim::DLGT_MAX, MesaLimits::dlg_t_max),
    (tlim::DLGT_MAX_AT_HIGH_T, MesaLimits::dlg_t_max_high_t),
    (tlim::DELTA_YE_HIGHT, MesaLimits::dye_high_t),
    (tlim::DX_DIV_X_CNTR, MesaLimits::dx_div_x_cntr),
    (tlim::LG_XH_CNTR, MesaLimits::lg_xh_cntr),
    (tlim::LG_XHE_CNTR, MesaLimits::lg_xhe_cntr),
    (tlim::LG_XC_CNTR, MesaLimits::lg_xc_cntr),
    (tlim::LG_XNE_CNTR, MesaLimits::lg_xne_cntr),
    (tlim::LG_XO_CNTR, MesaLimits::lg_xo_cntr),
    (tlim::LG_XSI_CNTR, MesaLimits::lg_xsi_cntr),
    (tlim::XH_CNTR, MesaLimits::xh_cntr),
    (tlim::XHE_CNTR, MesaLimits::xhe_cntr),
    (tlim::XC_CNTR, MesaLimits::xc_cntr),
    (tlim::XNE_CNTR, MesaLimits::xne_cntr),
    (tlim::XO_CNTR, MesaLimits::xo_cntr),
    (tlim::XSI_CNTR, MesaLimits::xsi_cntr),
    (tlim::DMSTAR, MesaLimits::dmstar),
    (tlim::DEL_MDOT, MesaLimits::delta_mdot),
    (tlim::ADJUST_J_Q, MesaLimits::adjust_j_q),
    (tlim::LGL, MesaLimits::dlg_l),
    (tlim::DT_DIV_MIN_DR_DIV_CS, MesaLimits::dt_div_min_dr_div_cs),
    (tlim::DELTA_HR, MesaLimits::delta_hr),
    (tlim::DX_NUC_DROP, MesaLimits::dx_nuc_drop),
];

/// The centre-abundance checks, which return when `mix_factor` and
/// `dxdt_nuc_factor` are both `0` (`timestep.f90:1492-1866`).
const CENTRE_X_SLOTS: &[usize] = &[
    tlim::DX_DIV_X_CNTR,
    tlim::LG_XH_CNTR,
    tlim::LG_XHE_CNTR,
    tlim::LG_XC_CNTR,
    tlim::LG_XNE_CNTR,
    tlim::LG_XO_CNTR,
    tlim::LG_XSI_CNTR,
    tlim::XH_CNTR,
    tlim::XHE_CNTR,
    tlim::XC_CNTR,
    tlim::XNE_CNTR,
    tlim::XO_CNTR,
    tlim::XSI_CNTR,
];

/// Parameters of one centre `lg X` check: limit, hard limit, `_min`,
/// `_max`, `drop_only`.
type LgX = (f64, f64, f64, f64, bool);

/// The centre-abundance limits with the species each needs in the
/// network: MESA returns from the check when any of them is absent
/// (`net_iso(...) == 0`, `timestep.f90:1528-1867`). The checks below keep
/// the same guards.
pub const CENTRE_NEEDS: [(&str, &[&str]); 12] = [
    ("delta_lg_XH_cntr", &["h1"]),
    ("delta_lg_XHe_cntr", &["h1", "he4"]),
    ("delta_lg_XC_cntr", &["h1", "he4", "c12"]),
    ("delta_lg_XNe_cntr", &["h1", "he4", "c12", "ne20"]),
    ("delta_lg_XO_cntr", &["h1", "he4", "c12", "o16"]),
    ("delta_lg_XSi_cntr", &["h1", "he4", "c12", "si28"]),
    ("delta_XH_cntr", &["h1"]),
    ("delta_XHe_cntr", &["he4"]),
    ("delta_XC_cntr", &["c12"]),
    ("delta_XNe_cntr", &["ne20"]),
    ("delta_XO_cntr", &["o16"]),
    ("delta_XSi_cntr", &["si28"]),
];

/// The centre-abundance limits MESA skips for a network of `species`,
/// with the species each lacks.
#[must_use]
pub fn skipped_for_species(
    species: &Species,
) -> Vec<(&'static str, Vec<&'static str>)> {
    CENTRE_NEEDS
        .iter()
        .filter_map(|(name, needs)| {
            let absent: Vec<&str> = needs
                .iter()
                .copied()
                .filter(|n| species.index(n).is_none())
                .collect();
            (!absent.is_empty()).then_some((*name, absent))
        })
        .collect()
}

/// `dxdt_nuc` (s^-1) of one cell of the new model at a time, from the
/// network (each cell on its own, as MESA's `do1_net`,
/// `star/private/net.f90:165-378`) or from given rates.
struct CellRates<'a> {
    state: &'a State,
    out: Vec<f64>,
    src: RateSource<'a>,
}

#[allow(clippy::large_enum_variant)] // one per evaluation, not stored
enum RateSource<'a> {
    Network {
        net: &'a StarNetwork,
        ws: spyres_next_net::provider::NetWorkspace,
        zn: spyres_next_net::provider::ZoneNet,
        xs: SpeciesMajor,
        /// The EOS degeneracy of each cell (#2205).
        eta: Vec<[f64; 3]>,
    },
    #[cfg(test)]
    Given(&'a [f64]),
}

impl<'a> CellRates<'a> {
    fn new(
        nuc: Option<&'a NucRates>,
        state: &'a State,
        sp: usize,
    ) -> Result<Self, String> {
        let src = match nuc {
            Some(NucRates::Network(net)) => RateSource::Network {
                net,
                ws: net.workspace(),
                zn: spyres_next_net::provider::ZoneNet::default(),
                xs: SpeciesMajor::zeros(sp, 1),
                eta: net.eta_of(state)?,
            },
            #[cfg(test)]
            Some(NucRates::Given { dxdt, .. }) => RateSource::Given(dxdt),
            None => {
                return Err("dxdt_nuc is needed and the network is not \
                            passed to the limits"
                    .into())
            }
        };
        Ok(Self {
            state,
            out: vec![0.0; sp],
            src,
        })
    }

    /// `dxdt_nuc(:, k)` (0-based cell `k`).
    fn cell(&mut self, k: usize) -> Result<&[f64], String> {
        match &mut self.src {
            RateSource::Network {
                net,
                ws,
                zn,
                xs,
                eta,
            } => {
                for (j, v) in self.out.iter_mut().enumerate() {
                    *v = self.state.x.get(j, k);
                    xs.set(j, 0, *v);
                }
                let (abar, zbar) = net.species.abar_zbar(xs, 0);
                net.eval_zone::<Exact>(
                    ws,
                    &self.out,
                    self.state.ln_rho[k],
                    self.state.ln_t[k],
                    abar,
                    zbar,
                    eta[k],
                    zn,
                )
                .map_err(|e| format!("network at cell {k}: {}", e.0))?;
                for (j, o) in self.out.iter_mut().enumerate() {
                    *o = zn.dydt[j] * net.species.a()[j];
                }
            }
            #[cfg(test)]
            RateSource::Given(dxdt) => {
                let n = self.out.len();
                self.out.copy_from_slice(&dxdt[k * n..(k + 1) * n]);
            }
        }
        Ok(&self.out)
    }
}

/// MESA's default limits as a rail cap (lab `#2226`).
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)] // MESA's own flags, one per field.
pub struct MesaLimits {
    /// Off: no caps (the recipe default).
    pub enabled: bool,
    /// The controls, from the case's inlist.
    pub controls: MesaLimitControls,
    /// Mixed faces of the last split stage (`nz + 1`, surface first).
    pub mixed: Option<Arc<Mutex<Vec<bool>>>>,
    /// The try's `adjust_J_q`, written by the mesh's mass change
    /// ([`crate::rotation::TryAdjustJq`], `#2225`); `None` without
    /// rotation, and a state that carries `j_rot` is refused.
    pub adjust_j_q: Option<crate::rotation::TryAdjustJq>,
    /// MESA's `doing_relax`: on while a relaxation evolves the model
    /// (`relax.f90:4059,4140`); skips the `doing_relax`-guarded limits in
    /// `timestep.f90` (`:1270`, `:1290`, `:1321`, `:1352`, `:1378`, `:1425`,
    /// `:1949`, `:1969`; `#2225`).
    pub doing_relax: bool,
    /// MESA's `retry_for_v_above_clight` (`do_one_utils.f90:726-736`; default `true`).
    pub retry_for_v_above_clight: bool,
    /// `L_nuc / L_surf` of the try, written by the structure solve.
    lnuc_div_l: Option<Arc<AtomicU64>>,
    /// The try's sound speeds with the cell velocity `u`, written by the
    /// structure ([`SoundSlot`]).
    sound: Option<SoundSlot>,
    /// Central `ln P` (dyn cm^-2) of the try, written by the structure solve.
    ln_p_cntr: Option<Arc<AtomicU64>>,
    /// The last judged try's central `ln P`, saved on acceptance.
    pending_ln_p_cntr: Option<f64>,
    /// The last accepted step's central `ln P` (`lnPeos_start(nz)`).
    ln_p_cntr_old: Option<f64>,
    /// The cap in a dynamically unstable star; `None` (default): off.
    dynamical: Option<DynamicalCap>,
    /// Model number of the last judged try where [`DynamicalCap`] won.
    pending_dynamical_model: Option<u64>,
    /// Accepted steps where [`DynamicalCap`] selected the next timestep.
    pub dynamical_stats: Arc<Mutex<DynamicalCapStats>>,
    /// The try's burning powers, written by the structure solve.
    burn_powers: Option<PowerSlot>,
    /// Where the burning leaves its end rates ([`Self::with_burn_end`]).
    burn_end: Option<crate::safeguards::Safeguards>,
    /// The last judged try's powers, which become `powers_old` when it is
    /// accepted.
    pending_powers: Option<BurnPowers>,
    /// The last accepted try's powers (MESA's `power_*_old`).
    powers_old: Option<BurnPowers>,
    /// `(model_number, mdot_old, mdot_cur)` (`g s^-1`) for `check_delta_mdot`.
    prev_mdot: Arc<Mutex<Option<(u64, f64, f64)>>>,
    /// The last judged try's `(dt, ratio)`, which become `old` when it is
    /// accepted.
    pending: Option<(f64, f64)>,
    /// The last accepted step's `(dt, ratio)` (`dt_old`,
    /// `dt_limit_ratio_old`).
    old: Option<(f64, f64)>,
    /// A try was rejected since the last judged try (a retry).
    rejected: bool,
    neg_xa_rejected: bool,
    /// Shared flag raised on `Rejection::Negative` (`min_xa_hard_limit`).
    neg_xa_pending: Option<Arc<AtomicBool>>,
    /// Shared retry hold state (`timestep_hold`, `model_number_for_last_retry`),
    /// read by both `MesaLimits` and `other_timestep_limit` so both apply the
    /// exact same `skip_hard_limits` rule (`timestep.f90:107-113`).
    pub retry_state: Arc<Mutex<RetryHold>>,
    /// A step has been accepted: `doing_first_model_of_run` is false.
    started: bool,
    /// The verdict on the last judged try.
    verdict: Option<LimitVerdict>,
    /// The limiting reason and next step of the last judged try.
    last_why: Option<(&'static str, f64)>,
    /// The network's species: names (`net_iso`), `A` and `Z`.
    species: Arc<Species>,
    /// `Teff` and `L_phot` at the photosphere inside the model.
    phot: Option<Arc<crate::photosphere::PhotTeff>>,
    /// The face coefficients the try mixed with (MESA's `sig`, g s^-1,
    /// `nz + 1`, surface first), written by the transport stage.
    face_sig: Option<Arc<Mutex<Vec<f64>>>>,
    /// The source of `dxdt_nuc` and `chem_isos% W` for `dX_nuc_drop`.
    nuc: Option<NucRates>,
    /// `op_split_burn_min_T` (K) when the case splits burning.
    split_burn_min_t: Option<f64>,
    /// The split burn, whose record of the try gives MESA's
    /// `burn_num_iters` (`check_burn_steps_limit`).
    op_split: Option<crate::opsplit::SharedOpSplit>,
    /// A given split-burn record in place of `op_split`'s, for the tests.
    #[cfg(test)]
    split_given: Option<crate::opsplit::SplitTry>,
    /// The `log10` of the `check_lgL` limits: [`Exact`]'s, rounded to
    /// nearest. MESA's rounds toward zero; the tests put that one in to
    /// compare the rule with the frozen engine bit for bit.
    log10: fn(f64) -> f64,
    /// MESA's `D_mix` at each face (cm^2 s^-1, `nz`, surface first) of the
    /// try, written by the transport stage, for `check_dX`'s cut-off.
    face_d: Option<Arc<Mutex<Vec<f64>>>>,
    /// The faces (`nz`) the `min_D_mix` floor alone mixed, from the same
    /// stage.
    face_floor_only: Option<Arc<Mutex<Vec<bool>>>>,
    /// The `min_D_mix` floor's settings when the case sets it.
    min_d_mix: Option<crate::glitches::MinDMix>,
    /// Regrowth after a cut by the response corrector (`#2226`, departure
    /// from MESA): the shared size to regrow to and the growth factor per
    /// step while below it.
    regrowth: Option<(crate::time::Regrowth, f64)>,
    /// `eps_nuc` and pressure scale height per cell of the try, written by
    /// the structure solve, for `check_dlog_eps_nuc_change`.
    eps_nuc_state: Option<EpsNucSlot>,
    /// Convective/Schwarzschild face flags (`nz`, `[k][0]` convective),
    /// written by the transport stage, for `check_dlog_eps_nuc_change`.
    mesa_faces: Option<Arc<Mutex<Vec<[bool; 2]>>>>,
    /// Convective boundary locations (`StepBoundaries.loc`, 0-based),
    /// written by the transport stage, for `check_dlog_eps_nuc_change`.
    conv_bdys: Option<crate::remesh::SharedBoundaries>,
    /// Given `eps_nuc_start` per cell in place of the network evaluation,
    /// for unit tests.
    #[cfg(test)]
    eps_nuc_start_given: Option<Vec<f64>>,
}

/// Where `check_dX_nuc_drop` takes `dxdt_nuc` (s^-1) and the atomic weights
/// `W` from.
#[derive(Debug, Clone)]
enum NucRates {
    /// The run's network, evaluated at the new model.
    Network(Arc<StarNetwork>),
    /// Given rates (`dxdt[k * species + j]`) and weights, for the tests.
    #[cfg(test)]
    Given { w: Vec<f64>, dxdt: Vec<f64> },
}

impl Component for MesaLimits {
    fn name(&self) -> &'static str {
        "mesa-limits (lab)"
    }

    fn on_reject(&mut self) {
        self.rejected = true;
        self.pending_dynamical_model = None;
        if self
            .neg_xa_pending
            .as_ref()
            .is_some_and(|f| f.swap(false, Ordering::Relaxed))
        {
            self.neg_xa_rejected = true;
        }
    }

    /// A redo is not a retry: MESA's `prepare_to_redo` leaves
    /// `timestep_hold` and `model_number_for_last_retry` alone
    /// (`evolve.f90:2148-2173`, against `prepare_to_retry`'s
    /// `evolve.f90:2266-2275`), and the next judged try overwrites what this
    /// one left pending.
    fn on_redo(&mut self) {
        self.pending_dynamical_model = None;
        if let Some(f) = &self.neg_xa_pending {
            f.store(false, Ordering::Relaxed);
        }
    }

    /// The accepted try's `(dt, ratio)` become `dt_old` and
    /// `dt_limit_ratio_old` (`evolve_support.f90:83, 103`).
    fn on_accept(&mut self, _accepted: &State) {
        self.started = true;
        if let Some(p) = self.pending.take() {
            self.old = Some(p);
        }
        if let Some(p) = self.pending_powers.take() {
            self.powers_old = Some(p);
        }
        if let Some(lp) = self.pending_ln_p_cntr.take() {
            self.ln_p_cntr_old = Some(lp);
        }
        if let Some(model) = self.pending_dynamical_model.take() {
            let mut st = self
                .dynamical_stats
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            st.record(model);
        }
    }

    /// `[dt_old, ratio_old (0: none), timestep_hold,
    /// model_number_for_last_retry, started (0 or 1)]`, the old burning
    /// powers `[nuc, h, he, z, photo]`, and `ln_p_cntr_old` (NaN: none).
    fn snapshot(&self) -> Vec<f64> {
        let (d, r) = self.old.unwrap_or((0.0, 0.0));
        let p = self.powers_old.unwrap_or(BurnPowers::UNSET);
        let rs = *self.retry_state.lock().unwrap_or_else(|e| e.into_inner());
        #[allow(clippy::cast_precision_loss)]
        let v = vec![
            d,
            r,
            rs.hold as f64,
            rs.last_retry_model as f64,
            f64::from(u8::from(self.started)),
            p.nuc,
            p.h,
            p.he,
            p.z,
            p.photo,
            self.ln_p_cntr_old.unwrap_or(f64::NAN),
        ];
        v
    }

    fn restore(&mut self, data: &[f64]) -> Result<(), String> {
        let [d, r, h, l, s, nuc, ph, he, z, photo, lp] = data else {
            return Err(format!(
                "{}: a snapshot has 11 numbers, got {}",
                self.name(),
                data.len()
            ));
        };
        let p = BurnPowers {
            nuc: *nuc,
            h: *ph,
            he: *he,
            z: *z,
            photo: *photo,
        };
        self.powers_old = p.is_finite().then_some(p);
        self.pending_powers = None;
        self.ln_p_cntr_old = lp.is_finite().then_some(*lp);
        self.pending_ln_p_cntr = None;
        self.old = (*r > 0.0).then_some((*d, *r));
        #[allow(clippy::cast_possible_truncation)]
        {
            let mut rs =
                self.retry_state.lock().unwrap_or_else(|e| e.into_inner());
            rs.hold = *h as i64;
            rs.last_retry_model = *l as i64;
        }
        self.started = *s != 0.0;
        self.pending = None;
        self.pending_dynamical_model = None;
        self.rejected = false;
        Ok(())
    }
}

impl MesaLimits {
    /// A rule with the given controls and mixed-face hook, for a network
    /// with species `species`.
    #[must_use]
    pub fn new(
        enabled: bool,
        controls: MesaLimitControls,
        mixed: Option<Arc<Mutex<Vec<bool>>>>,
        species: Arc<Species>,
    ) -> Self {
        Self {
            enabled,
            controls,
            mixed,
            adjust_j_q: None,
            doing_relax: false,
            retry_for_v_above_clight: true,
            lnuc_div_l: None,
            sound: None,
            ln_p_cntr: None,
            pending_ln_p_cntr: None,
            ln_p_cntr_old: None,
            dynamical: None,
            pending_dynamical_model: None,
            dynamical_stats: Arc::new(Mutex::new(DynamicalCapStats::default())),
            burn_powers: None,
            burn_end: None,
            pending_powers: None,
            powers_old: None,
            prev_mdot: Arc::new(Mutex::new(None)),
            pending: None,
            old: None,
            rejected: false,
            neg_xa_rejected: false,
            neg_xa_pending: None,
            retry_state: Arc::new(Mutex::new(RetryHold::INITIAL)),
            started: false,
            verdict: None,
            last_why: None,
            species,
            phot: None,
            face_sig: None,
            nuc: None,
            split_burn_min_t: None,
            op_split: None,
            #[cfg(test)]
            split_given: None,
            log10: Exact::log10,
            face_d: None,
            face_floor_only: None,
            min_d_mix: None,
            regrowth: None,
            eps_nuc_state: None,
            mesa_faces: None,
            conv_bdys: None,
            #[cfg(test)]
            eps_nuc_start_given: None,
        }
    }

    /// Sets MESA's `retry_for_v_above_clight` (`do_one_utils.f90:726-736`).
    #[must_use]
    pub const fn with_retry_for_v_above_clight(mut self, on: bool) -> Self {
        self.retry_for_v_above_clight = on;
        self
    }

    /// The index of species `name` in the network (`net_iso`); `None`
    /// when the network lacks it.
    fn iso(&self, name: &str) -> Option<usize> {
        self.species.index(name)
    }

    /// Marks the pending retry as caused by a mass fraction below
    /// `min_xa_hard_limit`, so the next hold uses
    /// `max(retry_hold, neg_mass_fraction_hold)` (`evolve.f90:2269-2272`).
    pub fn note_neg_xa_retry(&mut self) {
        self.neg_xa_rejected = true;
    }

    /// Attaches the shared flag raised by composition clean-up on
    /// `Rejection::Negative` (`min_xa_hard_limit`, `solver_support.f90:1415`).
    #[must_use]
    pub fn with_neg_xa_retry(mut self, slot: Option<Arc<AtomicBool>>) -> Self {
        self.neg_xa_pending = slot;
        self
    }

    /// Takes `L_nuc / L_surf` of each try from `slot` (bits of an `f64`,
    /// NaN until written), which the structure solve fills
    /// ([`crate::physics::StarStructure::lnuc_div_l`]).
    #[must_use]
    pub fn with_lnuc_div_l(mut self, slot: Option<Arc<AtomicU64>>) -> Self {
        self.lnuc_div_l = slot;
        self
    }

    /// Takes the central EOS pressure `ln P` (dyn cm^-2) of each try from
    /// `slot` (bits of an `f64`, NaN until written), which the structure
    /// solve fills ([`crate::physics::StarStructure::ln_p_cntr`]).
    #[must_use]
    pub fn with_ln_p_cntr(mut self, slot: Option<Arc<AtomicU64>>) -> Self {
        self.ln_p_cntr = slot;
        self
    }

    /// Takes the sound speeds of each try with the cell velocity `u` from
    /// `slot`, which the structure fills
    /// ([`crate::physics::StarStructure::sound`]), for
    /// `dt_div_min_dr_div_cs_limit`.
    #[must_use]
    pub fn with_sound(mut self, slot: Option<SoundSlot>) -> Self {
        self.sound = slot;
        self
    }

    /// Caps the step in a dynamically unstable star ([`DynamicalCap`]).
    #[must_use]
    pub const fn with_dynamical_cap(
        mut self,
        cap: Option<DynamicalCap>,
    ) -> Self {
        self.dynamical = cap;
        self
    }

    /// The largest next step of [`DynamicalCap`] after this try (s), `None`
    /// when it is off or the star is above the threshold.
    fn dynamical_cap(&self, end: &State) -> Result<Option<f64>, String> {
        let Some(cap) = self.dynamical else {
            return Ok(None);
        };
        if end.vel.is_none() && end.u.is_none() {
            return Ok(None);
        }
        if self.controls.force_timestep > 0.0 {
            return Err("the dynamical step cap and force_timestep are both \
                        set"
            .into());
        }
        let slot = self
            .sound
            .as_ref()
            .ok_or("dynamical cap: no sound speeds of the try")?;
        let s = slot
            .lock()
            .map_err(|_| "dynamical cap: poisoned sound speeds".to_owned())?;
        let (mean, t_dyn) =
            dynamical_state(&end.dm, &end.ln_r, &s.cs, &s.gamma1, end.inner.m)?;
        if crate::diag::enabled() {
            crate::diag::set(
                "dynamical",
                format!("gamma1 mean {mean:.4e} t_dyn {t_dyn:.4e} s"),
            );
        }
        Ok((mean < cap.gamma_threshold).then_some(cap.factor * t_dyn))
    }

    /// Takes `Teff` and `L_phot` of the photosphere inside the model from
    /// `phot` (approximation 3).
    #[must_use]
    pub fn with_phot_teff(
        mut self,
        phot: Option<Arc<crate::photosphere::PhotTeff>>,
    ) -> Self {
        self.phot = phot;
        self
    }

    /// `[(Teff, L_phot)]` (K, erg s^-1) of `[end, start]`
    /// (approximation 3).
    fn teff_l(
        &self,
        end: &State,
        start: &State,
    ) -> Result<[(f64, f64); 2], String> {
        let at = |s: &State| -> Result<(f64, f64), String> {
            Ok(match &self.phot {
                Some(p) => p.of(s)?,
                None => None,
            }
            .unwrap_or_else(|| (teff(s), s.lum[0])))
        };
        Ok([at(end)?, at(start)?])
    }

    /// Reads `dX` and `dX/X` from the end rate of the burning, which a
    /// two-step solve leaves in `tally` (`#2226`, departure from MESA's
    /// `check_dX`; `None`: MESA's).
    ///
    /// Under backward Euler a cell that only burns loses `dt` times its end
    /// rate, so MESA's `dX/X` is the step over the cell's burning time. A
    /// two-step cell loses an amount that also depends on the step before,
    /// and near exhaustion its end value falls much faster than the step
    /// grows; the same quantity as MESA's is then the end rate times the
    /// step. MESA also returns 0 for a ratio at or below 1, which lets the
    /// next step grow at once; the ratio itself is returned here.
    #[must_use]
    pub fn with_burn_end(
        mut self,
        tally: Option<crate::safeguards::Safeguards>,
    ) -> Self {
        self.burn_end = tally;
        self
    }

    /// Takes the burning powers of each try from `slot`, which the
    /// structure solve fills
    /// ([`crate::physics::StarStructure::burn_powers`]).
    #[must_use]
    pub fn with_burn_powers(mut self, slot: Option<PowerSlot>) -> Self {
        self.burn_powers = slot;
        self
    }

    /// Takes the face coefficients of each try from `face_sig`, which the
    /// transport stage fills
    /// ([`crate::mixing::ConvectiveMixing::face_sig`]), and `dxdt_nuc`
    /// from `net` at the new model, for `check_dX_nuc_drop`.
    #[must_use]
    pub fn with_nuc_drop(
        mut self,
        face_sig: Option<Arc<Mutex<Vec<f64>>>>,
        net: Option<Arc<StarNetwork>>,
    ) -> Self {
        self.face_sig = face_sig;
        self.nuc = net.map(NucRates::Network);
        self
    }

    /// MESA's `op_split_burn_min_T` (K) when the case sets
    /// `op_split_burn`: the `check_lgL` limits then stop the run while a
    /// cell of the start model is at least that hot.
    #[must_use]
    pub const fn with_split_burn(mut self, min_t: Option<f64>) -> Self {
        self.split_burn_min_t = min_t;
        self
    }

    /// Reads the split burn's record of each try for
    /// `check_burn_steps_limit`, and rejects every try that holds a
    /// truncated burn ([`crate::opsplit`], `#2348`).
    #[must_use]
    pub fn with_op_split(
        mut self,
        op_split: Option<crate::opsplit::SharedOpSplit>,
    ) -> Self {
        self.op_split = op_split;
        self
    }

    /// The split burn's record of the try `start -> dt`, or `None` when
    /// the case does not split burning or the last burn was of another
    /// try (a try that burned nothing).
    fn split_record(
        &self,
        start: &State,
        dt: f64,
    ) -> Result<Option<crate::opsplit::SplitTry>, String> {
        #[cfg(test)]
        if let Some(r) = &self.split_given {
            #[allow(clippy::float_cmp)] // the test's own key, copied
            let this_try = r.key == Some((start.age, dt));
            return Ok(this_try.then(|| r.clone()));
        }
        let Some(os) = &self.op_split else {
            return Ok(None);
        };
        let r = os.record().map_err(|e| e.to_string())?;
        #[allow(clippy::float_cmp)] // the burn's own key, copied
        let this_try = r.key == Some((start.age, dt));
        Ok(this_try.then_some(r))
    }

    /// `check_burn_steps_limit` (`timestep.f90:411-424`, with
    /// `check_integer_limit`, `:383-408`): the largest `burn_num_iters`
    /// over the cells hotter than `op_split_burn_min_T` at the new model,
    /// once a cell of the start model is that hot.
    fn burn_steps(
        &self,
        start: &State,
        end: &State,
        dt: f64,
        skip_hard: bool,
    ) -> Ck {
        let Some(min_t) = self.split_burn_min_t else {
            return Ck::Skip;
        };
        if start.ln_t.iter().all(|v| Exact::exp(*v) < min_t) {
            return Ck::Skip;
        }
        let rec = match self.split_record(start, dt) {
            Ok(Some(r)) => r,
            Ok(None) => return Ck::Skip,
            Err(m) => return Ck::Stop(m),
        };
        let nz = end.n_zones();
        if rec.num_iters.len() != nz {
            return Ck::Stop(format!(
                "check_burn_steps_limit: the split burn recorded {} cells \
                 for {nz}",
                rec.num_iters.len()
            ));
        }
        // `maxval(burn_num_iters, mask = T > op_split_burn_min_T)`; an
        // empty mask gives a value <= 0, which keeps going.
        let value = (0..nz)
            .filter(|&k| Exact::exp(end.ln_t[k]) > min_t)
            .map(|k| rec.num_iters[k])
            .max()
            .unwrap_or(0);
        #[allow(clippy::cast_precision_loss)] // counts far below 2^53
        let value = value as f64;
        let (lim, hard) = (
            self.controls.burn_steps_limit,
            self.controls.burn_steps_hard_limit,
        );
        if value > hard && hard > 0.0 && !skip_hard {
            return Ck::Retry("num_burn_solver_steps hard limit".into());
        }
        if value <= 0.0 || lim <= 0.0 {
            return Ck::Set(0.0);
        }
        // Less a bit, so the step may grow at `value == limit` (`:405`).
        let r = value / lim - 0.05;
        Ck::Set(if r <= 1.0 { 0.0 } else { r })
    }

    /// Takes `D_mix` of each try and the faces the floor alone mixed from
    /// `faces`, which the transport stage fills
    /// ([`crate::mixing::ConvectiveMixing::face_d`]), and the `min_D_mix`
    /// floor's settings, for `check_dX` under `set_min_D_mix`.
    #[must_use]
    pub fn with_d_mix(
        mut self,
        faces: Option<FloorFaces>,
        min_d_mix: Option<crate::glitches::MinDMix>,
    ) -> Self {
        (self.face_d, self.face_floor_only) = faces.unzip();
        self.min_d_mix = min_d_mix;
        self
    }

    /// Regrowth after a cut by the response corrector (`#2226`, departure
    /// from MESA): while `regrowth` holds a size above the step, the next
    /// step may grow by up to `factor`, to that size, in place of
    /// `max_timestep_factor`.
    #[must_use]
    pub fn with_regrowth(
        mut self,
        regrowth: Option<(crate::time::Regrowth, f64)>,
    ) -> Self {
        self.regrowth = regrowth;
        self
    }

    /// Takes `eps_nuc` and `scale_height` from `eps_nuc_state`, the
    /// convective faces from `mesa_faces`, and the convective boundary
    /// locations from `conv_bdys`, for `check_dlog_eps_nuc_change`.
    #[must_use]
    pub fn with_eps_nuc_limit(
        mut self,
        eps_nuc_state: Option<EpsNucSlot>,
        mesa_faces: Option<Arc<Mutex<Vec<[bool; 2]>>>>,
        conv_bdys: Option<crate::remesh::SharedBoundaries>,
    ) -> Self {
        self.eps_nuc_state = eps_nuc_state;
        self.mesa_faces = mesa_faces;
        self.conv_bdys = conv_bdys;
        self
    }

    /// Evaluates `eps_nuc` at every cell of `state` (`start`, post-remesh
    /// mesh) for `check_dlog_eps_nuc_change`.
    fn eps_nuc_start_of(&self, state: &State) -> Result<Vec<f64>, String> {
        #[cfg(test)]
        if let Some(given) = &self.eps_nuc_start_given {
            return Ok(given.clone());
        }
        let Some(NucRates::Network(net)) = self.nuc.as_ref() else {
            return Err(
                "check_dlog_eps_nuc_change: eps_nuc_start is needed and the \
                 network is not passed to the limits"
                    .into(),
            );
        };
        let nz = state.n_zones();
        let sp = self.species.n();
        let eta = net.eta_of(state)?;
        let mut ws = net.workspace();
        let mut zn = spyres_next_net::provider::ZoneNet::default();
        let mut xs = SpeciesMajor::zeros(sp, 1);
        let mut x = vec![0.0; sp];
        let mut out = Vec::with_capacity(nz);
        for k in 0..nz {
            for (j, v) in x.iter_mut().enumerate() {
                *v = state.x.get(j, k);
                xs.set(j, 0, *v);
            }
            let (abar, zbar) = net.species.abar_zbar(&xs, 0);
            net.eval_zone::<Exact>(
                &mut ws,
                &x,
                state.ln_rho[k],
                state.ln_t[k],
                abar,
                zbar,
                eta[k],
                &mut zn,
            )
            .map_err(|e| format!("network at start cell {k}: {}", e.0))?;
            out.push(zn.eps_nuc);
        }
        Ok(out)
    }

    /// `check_dlog_eps_nuc_change` (`star/private/timestep.f90:1438-1481`,
    /// frozen `evolve/timestep_checks.rs:1618-1679`).
    fn dlog_eps_nuc(&self, t: &Try<'_>) -> Ck {
        let c = &self.controls;
        if c.dlog_eps_nuc_off() {
            return Ck::Skip;
        }
        let nz = t.s1.n_zones();
        let Some(snap) = self
            .eps_nuc_state
            .as_ref()
            .and_then(|s| s.lock().ok().and_then(|g| g.clone()))
        else {
            return Ck::Stop(
                "check_dlog_eps_nuc_change: eps_nuc and scale_height are not \
                 passed to the limits"
                    .into(),
            );
        };
        if snap.eps_nuc.len() != nz || snap.scale_height.len() != nz {
            return Ck::Stop(format!(
                "check_dlog_eps_nuc_change: snapshot holds {} eps_nuc and {} \
                 scale_height entries for {nz} cells",
                snap.eps_nuc.len(),
                snap.scale_height.len()
            ));
        }
        let faces = read_shared(self.mesa_faces.as_ref());
        if faces.len() != nz {
            return Ck::Stop(format!(
                "check_dlog_eps_nuc_change: mesa_faces holds {} entries for \
                 {nz} cells",
                faces.len()
            ));
        }
        let Some(sb) = self
            .conv_bdys
            .as_ref()
            .and_then(|b| b.lock().ok().and_then(|g| g.clone()))
        else {
            return Ck::Stop(
                "check_dlog_eps_nuc_change: convective boundaries are not \
                 passed to the limits"
                    .into(),
            );
        };
        if sb.nz != nz {
            return Ck::Stop(format!(
                "check_dlog_eps_nuc_change: conv_bdys holds nz = {} for {nz} \
                 cells",
                sb.nz
            ));
        }
        let conv_bdy_loc: Vec<usize> =
            sb.loc.iter().copied().filter(|&loc| loc < nz).collect();
        let eps_nuc_start = match self.eps_nuc_start_of(t.s0) {
            Ok(v) => v,
            Err(m) => return Ck::Stop(m),
        };
        if eps_nuc_start.len() != nz {
            return Ck::Stop(format!(
                "check_dlog_eps_nuc_change: eps_nuc_start holds {} entries \
                 for {nz} cells",
                eps_nuc_start.len()
            ));
        }
        let limit_ratio = Exact::pow(10.0, c.delta_log_eps_nuc_limit);
        let mut max_eps_ratio = limit_ratio;
        let mut k_max = 0_usize;
        'zoneloop: for k in 0..nz {
            if eps_nuc_start[k] < 1.0 {
                continue;
            }
            let r_eps = snap.eps_nuc[k] / eps_nuc_start[k];
            let k_next = (k + 1).min(nz - 1);
            if !faces[k][0] && !faces[k_next][0] && r_eps > max_eps_ratio {
                let r_k = Exact::exp(t.s1.ln_r[k]);
                for &b_loc in &conv_bdy_loc {
                    let delta_r = (Exact::exp(t.s1.ln_r[b_loc]) - r_k).abs();
                    if delta_r <= snap.scale_height[k] {
                        continue 'zoneloop;
                    }
                }
                max_eps_ratio = r_eps;
                k_max = k + 1;
            }
        }
        let delta_eps = if k_max > 0 {
            (self.log10)(max_eps_ratio)
        } else {
            0.0
        };
        check_change(
            delta_eps,
            c.delta_log_eps_nuc_limit,
            c.delta_log_eps_nuc_hard_limit,
            c.time_delta_coeff,
            t.skip_hard,
            "delta_log_eps_nuc",
        )
    }

    /// `check_dX`'s cut-off (`timestep.f90:532-548`): the faces whose
    /// cells it skips. Without `set_min_D_mix` the mixed faces. With it,
    /// and a central `Ye` of the new model at least
    /// `min_center_Ye_for_min_D_mix`, the mixed faces with `D_mix >
    /// min_D_mix`, so cells held at the floor are checked; below that `Ye`
    /// those with `D_mix > 0`. MESA locates the mixing boundaries before
    /// the floor (`mix_info.f90:220, 241-247`), so the faces the floor
    /// alone mixed are taken out of `mixed`. A stop when the floor's
    /// settings, `D_mix` or those faces are not passed in.
    fn d_mix_cutoff(
        &self,
        end: &State,
        mixed: &mut [bool],
    ) -> Result<Vec<bool>, String> {
        if !self.controls.set_min_d_mix {
            return Ok(mixed.to_vec());
        }
        let Some(f) = self.min_d_mix else {
            return Err("check_dX: set_min_D_mix is on and the floor's \
                        settings are not passed to the limits"
                .into());
        };
        let nz = end.n_zones();
        let (d, floor_only) = (
            read_shared(self.face_d.as_ref()),
            read_shared(self.face_floor_only.as_ref()),
        );
        if d.len() != nz || floor_only.len() != nz {
            return Err(format!(
                "check_dX: D_mix and the faces the floor mixed hold {} and \
                 {} entries for {nz} cells",
                d.len(),
                floor_only.len()
            ));
        }
        let (sp, c) = (&*self.species, nz - 1);
        let az: Vec<(f64, f64)> =
            (0..sp.n()).map(|j| (sp.a()[j], sp.z()[j])).collect();
        let x: Vec<f64> = (0..sp.n()).map(|j| end.x.get(j, c)).collect();
        let cutoff = if crate::glitches::ye(&x, &az) >= f.min_center_ye {
            f.min_d_mix
        } else {
            0.0
        };
        let mut skip = mixed.to_vec();
        for k in 0..nz {
            skip[k] = mixed[k] && d[k] > cutoff;
            mixed[k] = mixed[k] && !floor_only[k];
        }
        Ok(skip)
    }

    /// The burning powers in the slot, if written and finite.
    fn powers_now(&self) -> Option<BurnPowers> {
        self.burn_powers
            .as_ref()
            .and_then(|m| m.lock().ok().map(|p| *p))
            .filter(BurnPowers::is_finite)
    }

    /// The central `ln P` in the slot, if written and finite.
    fn ln_p_cntr_now(&self) -> Option<f64> {
        self.ln_p_cntr
            .as_ref()
            .map(|a| f64::from_bits(a.load(Ordering::Relaxed)))
            .filter(|v| v.is_finite())
    }

    /// The limiting reason (MESA's `dt_why_str`) and the next step (s) of
    /// the last judged try; `("retry", retry step)` after a hard limit.
    #[must_use]
    pub const fn last_why(&self) -> Option<(&'static str, f64)> {
        self.last_why
    }

    /// Every slot's ratio for the try `start -> end` of step `dt` (s), or
    /// the retry or stop that ends the evaluation (`do_timestep_limits`,
    /// `timestep.f90:93-381`, up to the `maxloc`). `first` is
    /// `doing_first_model_of_run`:
    /// only `varcontrol` is evaluated. A stop when the mixed faces are
    /// missing or do not match the zone count.
    #[must_use]
    pub fn evaluate(
        &self,
        start: &State,
        end: &State,
        dt: f64,
        skip_hard: bool,
        first: bool,
    ) -> Outcome {
        let mut r = vec![0.0; tlim::NUM + 1];
        let c = &self.controls;
        // check_varcontrol_limit, timestep.f90:2244-2291.
        let vc = varcontrol(start, end) / c.varcontrol_target.max(1e-99);
        r[tlim::STRUC] = vc;
        if vc > c.varcontrol_dt_limit_ratio_hard_max {
            return Outcome::Retry("varcontrol_dt_limit_ratio_hard_max".into());
        }
        if first {
            return Outcome::Ratios(r);
        }
        // check_burn_steps_limit, before check_dX (timestep.f90:144-146).
        match self.burn_steps(start, end, dt, skip_hard) {
            Ck::Skip => {}
            Ck::Set(v) => r[tlim::NUM_BURN_STEPS] = v,
            Ck::Retry(m) => return Outcome::Retry(m),
            Ck::Stop(m) => return Outcome::Stop(m),
        }
        let nz = end.n_zones();
        let mut mixed = read_shared(self.mixed.as_ref());
        if mixed.len() != nz + 1 {
            return Outcome::Stop(format!(
                "check_dX: the mixed faces of the split stage hold {} entries \
                 for {nz} cells (nz + 1 needed)",
                mixed.len()
            ));
        }
        let skip = match self.d_mix_cutoff(end, &mut mixed) {
            Ok(s) => s,
            Err(m) => return Outcome::Stop(m),
        };
        let phot = match self.teff_l(end, start) {
            Ok(v) => v,
            Err(m) => return Outcome::Stop(m),
        };
        let t = Try {
            s0: start,
            s1: end,
            phot,
            dt,
            mixed,
            skip,
            lnuc_div_l: self
                .lnuc_div_l
                .as_ref()
                .map(|a| f64::from_bits(a.load(Ordering::Relaxed)))
                .filter(|v| v.is_finite()),
            ln_p_cntr: self.ln_p_cntr_now().zip(self.ln_p_cntr_old),
            powers: self.powers_now(),
            powers_old: self.powers_old,
            skip_hard,
            ln_t_max: ln_t_max(end),
            lg_t_max: lg_t_max(end),
        };
        // `check_dX` and the centre-abundance checks return at once with
        // no mixing and no burning (`timestep.f90:501`, and `:1492`
        // through `:1866` in each of `check_dX_div_X_cntr` and the
        // `check_lg_X*_cntr` and `check_X*_cntr` checks), even when a
        // relax changes the composition itself.
        #[allow(clippy::float_cmp)] // MESA's own test, exactly zero
        let still = self.controls.mix_factor == 0.0
            && self.controls.dxdt_nuc_factor == 0.0;
        let dx = if still {
            Ok((0.0, 0.0))
        } else {
            self.dx_ratios(&t)
        };
        match dx {
            Ok((a, b)) => {
                r[tlim::DX] = a;
                r[tlim::DX_DIV_X] = b;
            }
            Err(m) => return Outcome::Retry(m),
        }
        for (slot, f) in CHECKS {
            if still && CENTRE_X_SLOTS.contains(slot) {
                continue;
            }
            match f(self, &t) {
                Ck::Skip => {}
                Ck::Set(v) => r[*slot] = v,
                Ck::Retry(m) => return Outcome::Retry(m),
                Ck::Stop(m) => return Outcome::Stop(m),
            }
        }
        Outcome::Ratios(r)
    }

    /// `check_dX` (`timestep.f90:476-673`): for every control `i`, the
    /// largest decrease (`dX_limit`) and relative decrease
    /// (`dX_div_X_limit`) of species `dX_limit_species(i)` over cells with
    /// no mixed face and away from inner mixing boundaries
    /// (`dX_mix_dist_limit`, the `binary_search` rule, `timestep.f90:
    /// 546-553`). Upstream quirks kept: `'X'` and `'Y'` match no species
    /// (`cid /= a .or. cid /= b` always holds, `timestep.f90:563-566`), and
    /// `dX_decreases_only` is indexed by species, not by control
    /// (`timestep.f90:575`). Returns the retry message of a hard limit.
    fn dx_ratios(&self, t: &Try) -> Result<(f64, f64), String> {
        let (c, tab) = (&self.controls, &*self.species);
        let coeff = c.time_delta_coeff;
        let (s0, s1) = (t.s0, t.s1);
        let nz = s1.n_zones();
        let mixed = &t.mixed;
        // Mass inside each face, face f above cell f (surface first).
        let mut m_face = vec![0.0; nz + 1];
        for f in (0..nz).rev() {
            m_face[f] = m_face[f + 1] + s1.dm[f];
        }
        // Boundaries from the centre outwards (mix_info.f90:823-850).
        let mut bdy: Vec<f64> = Vec::new();
        let mut inside = mixed[nz - 1];
        for f in (1..nz - 1).rev() {
            if inside != mixed[f] {
                bdy.push(m_face[f]);
                inside = mixed[f];
            }
        }
        let dist = c.dx_mix_dist_limit * M_SUN;
        let (mut out_dx, mut out_div) = (0.0_f64, 0.0_f64);
        let whole = self.burn_end.is_some();
        let end = self
            .burn_end
            .as_ref()
            .and_then(|tally| burn_end_of_try(tally, s0, t.dt, nz * tab.n()));
        for i in 0..MAX_DX {
            if c.dx_limit[i] >= 1.0
                && c.dx_hard_limit[i] >= 1.0
                && c.dx_div_x_limit[i] >= 1.0
                && c.dx_div_x_hard_limit[i] >= 1.0
            {
                continue;
            }
            let dx_lim = c.dx_limit[i] * coeff;
            let dx_hard = c.dx_hard_limit[i] * coeff;
            let (div_lim, div_hard) =
                if t.lg_t_max > c.dx_div_x_at_high_t_limit_lgt_min[i] {
                    (
                        c.dx_div_x_at_high_t_limit[i],
                        c.dx_div_x_at_high_t_hard_limit[i],
                    )
                } else {
                    (c.dx_div_x_limit[i], c.dx_div_x_hard_limit[i])
                };
            let (div_lim, div_hard) = (div_lim * coeff, div_hard * coeff);
            let sp = c.dx_limit_species[i].as_str();
            let species: Vec<usize> = match sp {
                "X" | "Y" => Vec::new(),
                "Z" => (0..tab.n()).filter(|&j| tab.z()[j] > 2.0).collect(),
                _ => self.iso(sp).into_iter().collect(),
            };
            let (mut max_dx, mut max_div) = (-1.0_f64, -1.0_f64);
            for cell in 0..nz {
                if t.skip[cell] || t.skip[cell + 1] {
                    continue;
                }
                let m = m_face[cell];
                let n = bdy.len();
                if n > 1 && m >= bdy[0] && m < bdy[n - 1] {
                    let b = bdy.iter().rposition(|q| *q <= m).unwrap_or(0);
                    if m - bdy[b] < dist {
                        continue;
                    }
                }
                for &j in &species {
                    let x = s1.x.get(j, cell);
                    let mut d = s0.x.get(j, cell) - x;
                    if let Some(b) = &end {
                        d += b.excess[cell * tab.n() + j];
                    }
                    if !c.dx_decreases_only[j] && d < 0.0 {
                        d = -d;
                    }
                    if x >= c.dx_limit_min_x[i] {
                        if !t.skip_hard && d > dx_hard {
                            return Err(format!(
                                "dX {} hard limit",
                                tab.names()[j]
                            ));
                        }
                        max_dx = max_dx.max(d);
                    }
                    if x >= c.dx_div_x_limit_min_x[i] {
                        let dd = d / x;
                        if !t.skip_hard && dd > div_hard {
                            return Err(format!(
                                "dX_div_X {} hard limit",
                                tab.names()[j]
                            ));
                        }
                        max_div = max_div.max(dd);
                    }
                }
            }
            if dx_lim > 0.0 {
                let q = max_dx / dx_lim;
                if q > out_dx {
                    out_dx = if q <= 1.0 && !whole { 0.0 } else { q };
                }
            }
            if div_lim > 0.0 {
                let q = max_div / div_lim;
                if q > out_div {
                    out_div = if q <= 1.0 && !whole { 0.0 } else { q };
                }
            }
        }
        Ok((out_dx, out_div))
    }

    /// `check_dL_div_L` (`timestep.f90:676-729`); upstream does not zero
    /// the ratio at or below 1.
    fn dl_div_l(&self, t: &Try) -> Ck {
        let c = &self.controls;
        let min_l = L_SUN * c.dl_div_l_limit_min_l;
        let lim = c.dl_div_l_limit * c.time_delta_coeff;
        let hard = c.dl_div_l_hard_limit * c.time_delta_coeff;
        if min_l <= 0.0 || (lim <= 0.0 && hard <= 0.0) {
            return Ck::Skip;
        }
        let mut mx = -1.0_f64;
        for k in 0..t.s1.n_zones() {
            let l = t.s1.lum[k];
            if l >= min_l {
                let q = (l - t.s0.lum[k]).abs() / l;
                if hard > 0.0 && !t.skip_hard && q > hard {
                    return Ck::Retry("dL_div_L hard limit".into());
                }
                mx = mx.max(q);
            }
        }
        if lim <= 0.0 {
            return Ck::Skip;
        }
        Ck::Set(mx / lim)
    }

    /// `get_dlg*_info` with `check_dlg*_change` for one per-cell log
    /// quantity (`timestep.f90:812-899, 946-986`): the largest absolute
    /// change over cells at or above the gate.
    #[allow(clippy::too_many_arguments)]
    fn whole_star(
        &self,
        t: &Try,
        new: &[f64],
        old: &[f64],
        gate_lg: f64,
        lim: f64,
        hard: f64,
        msg: &str,
    ) -> Ck {
        let gate = LN10 * gate_lg;
        let mut best: Option<f64> = None;
        for (a, b) in new.iter().zip(old) {
            if *a < gate {
                continue;
            }
            let d = (a - b).abs();
            if d > best.unwrap_or(0.0) {
                best = Some(d);
            }
        }
        best.map_or(Ck::Skip, |d| {
            check_change(
                d / LN10,
                lim,
                hard,
                self.controls.time_delta_coeff,
                t.skip_hard,
                msg,
            )
        })
    }

    fn dlg_rho(&self, t: &Try) -> Ck {
        let c = &self.controls;
        self.whole_star(
            t,
            &t.s1.ln_rho,
            &t.s0.ln_rho,
            c.delta_lgrho_limit_min_lgrho,
            c.delta_lgrho_limit,
            c.delta_lgrho_hard_limit,
            "delta_lgRho",
        )
    }

    fn dlg_t(&self, t: &Try) -> Ck {
        let c = &self.controls;
        self.whole_star(
            t,
            &t.s1.ln_t,
            &t.s0.ln_t,
            c.delta_lgt_limit_min_lgt,
            c.delta_lgt_limit,
            c.delta_lgt_hard_limit,
            "delta_lgT",
        )
    }

    fn dlg_r(&self, t: &Try) -> Ck {
        let c = &self.controls;
        self.whole_star(
            t,
            &t.s1.ln_r,
            &t.s0.ln_r,
            c.delta_lgr_limit_min_lgr,
            c.delta_lgr_limit,
            c.delta_lgr_hard_limit,
            "delta_lgR",
        )
    }

    /// The controls of `check_lgL` for `which` at `log10 T_max = lg_t`:
    /// `(lim, hard_lim, lgL_min, drop_factor, relative_limit, msg)`, or
    /// `None` where the temperature gates skip the check.
    fn lgl_controls(
        &self,
        which: Burn,
        lg_t: f64,
    ) -> Option<(f64, f64, f64, f64, f64, &'static str)> {
        let c = &self.controls;
        Some(match which {
            Burn::H => (
                c.delta_lgl_h_limit,
                c.delta_lgl_h_hard_limit,
                c.lgl_h_burn_min,
                c.lgl_h_drop_factor,
                c.lgl_h_burn_relative_limit,
                "check_lgL_H_change",
            ),
            Burn::He => (
                c.delta_lgl_he_limit,
                c.delta_lgl_he_hard_limit,
                c.lgl_he_burn_min,
                c.lgl_he_drop_factor,
                c.lgl_he_burn_relative_limit,
                "check_lgL_He_change",
            ),
            Burn::Z => (
                c.delta_lgl_z_limit,
                c.delta_lgl_z_hard_limit,
                c.lgl_z_burn_min,
                c.lgl_z_drop_factor,
                c.lgl_z_burn_relative_limit,
                "check_lgL_z_change",
            ),
            Burn::Photo => {
                if lg_t < c.min_lgt_for_lgl_power_photo_limit {
                    return None;
                }
                (
                    c.delta_lgl_power_photo_limit,
                    c.delta_lgl_power_photo_hard_limit,
                    c.lgl_power_photo_burn_min,
                    c.lgl_power_photo_drop_factor,
                    0.0,
                    "check_lgL_power_photo_change",
                )
            }
            Burn::Nuc => {
                if lg_t > c.max_lgt_for_lgl_nuc_limit {
                    return None;
                }
                let high_t = lg_t > c.delta_lgl_nuc_at_high_t_limit_lgt_min;
                let (l, h) = if high_t {
                    (
                        c.delta_lgl_nuc_at_high_t_limit,
                        c.delta_lgl_nuc_at_high_t_hard_limit,
                    )
                } else {
                    (c.delta_lgl_nuc_limit, c.delta_lgl_nuc_hard_limit)
                };
                (
                    l,
                    h,
                    c.lgl_nuc_burn_min,
                    c.lgl_nuc_drop_factor,
                    0.0,
                    "check_lgL_nuc_change",
                )
            }
        })
    }

    /// `check_lgL` (`timestep.f90:989-1095`) for `which`: the change of
    /// `log10` of the burning power, skipped below its `lgL_*_burn_min`,
    /// while a stronger other power exceeds it by `lgL_*_burn_relative_
    /// limit`, and before any power was computed (MESA's `-1`). A stop
    /// when the limit is on and the try's powers were not passed in.
    fn lgl(&self, t: &Try, which: Burn) -> Ck {
        let c = &self.controls;
        let Some((lim, hard, lgl_min, drop, rel, msg)) =
            self.lgl_controls(which, t.lg_t_max)
        else {
            return Ck::Skip;
        };
        // With both limits off no path below changes the slot.
        if lim <= 0.0 && hard <= 0.0 {
            return Ck::Skip;
        }
        // With op_split_burn MESA's powers in cells with T_start >=
        // op_split_burn_min_T come from the split burn: its categories
        // (net.f90:160-162) and its mean eps_nuc (hydro_vars.f90:157-162).
        if let Some(min_t) = self.split_burn_min_t {
            if t.s0.ln_t.iter().any(|v| Exact::exp(*v) >= min_t) {
                return Ck::Stop(format!(
                    "{msg}: with op_split_burn the burning powers of cells \
                     hotter than op_split_burn_min_T = {min_t:e} K come from \
                     the split burn, which is not passed to the limits"
                ));
            }
        }
        let Some(p) = t.powers else {
            return Ck::Stop(format!(
                "{msg}: the try's burning powers are not passed to the limits"
            ));
        };
        let Some(o) = t.powers_old else {
            return Ck::Skip;
        };
        let (new_l, other_l, old_l) = match which {
            Burn::H => (p.h, p.he.max(p.z), o.h),
            Burn::He => (p.he, p.h.max(p.z), o.he),
            Burn::Z => (p.z, p.h.max(p.he), o.z),
            Burn::Photo => (p.photo.abs(), 0.0, o.photo.abs()),
            Burn::Nuc => (p.nuc, 0.0, o.nuc),
        };
        if old_l < 0.0 {
            return Ck::Skip;
        }
        let (mut lim, mut hard) =
            (lim * c.time_delta_coeff, hard * c.time_delta_coeff);
        if new_l < old_l {
            lim *= drop;
            hard *= drop;
        }
        if new_l <= 0.0 || old_l <= 0.0 {
            return Ck::Skip;
        }
        let lg10 = |x: f64| (self.log10)(x.max(1e-99)); // `safe_log10`
        let lgl = lg10(new_l);
        if lgl < lgl_min {
            return Ck::Skip;
        }
        if other_l > 0.0 && lg10(other_l) - rel > lgl {
            return Ck::Skip;
        }
        let abs_change = (lgl - lg10(old_l)).abs();
        if hard > 0.0 && abs_change > hard && !t.skip_hard {
            return Ck::Retry(format!("{msg} hard limit"));
        }
        if lim <= 0.0 {
            return Ck::Skip;
        }
        let relative_excess = (abs_change - lim) / lim;
        let r = 1.0 / Exact::pow(c.timestep_dt_factor, relative_excess);
        Ck::Set(if r <= 1.0 { 0.0 } else { r })
    }

    /// `check_dlgTeff_change` (`timestep.f90:1261-1278`).
    fn dlg_teff(&self, t: &Try) -> Ck {
        if self.doing_relax {
            return Ck::Set(0.0);
        }
        let c = &self.controls;
        let (te, te0) = (t.phot[0].0, t.phot[1].0);
        if te0 <= 0.0 || te <= 0.0 {
            return Ck::Set(0.0);
        }
        zero_first(check_change(
            safe_log10(te / te0),
            c.delta_lgteff_limit,
            c.delta_lgteff_hard_limit,
            c.time_delta_coeff,
            t.skip_hard,
            "delta_lgTeff",
        ))
    }

    /// `check_dlgRho_cntr_change` (`timestep.f90:1415-1435`).
    fn dlg_rho_cntr(&self, t: &Try) -> Ck {
        if self.doing_relax {
            return Ck::Set(0.0);
        }
        let c = &self.controls;
        let k = t.s1.n_zones() - 1;
        zero_first(check_change(
            (t.s1.ln_rho[k] - t.s0.ln_rho[k]) / LN10,
            c.delta_lgrho_cntr_limit,
            c.delta_lgrho_cntr_hard_limit,
            c.time_delta_coeff,
            t.skip_hard,
            "delta_lgRho_cntr",
        ))
    }

    /// The `only_after_near_zams` gate (`timestep.f90:1379-1382,
    /// 1323-1326`): before, while `X_c > 0.1` and `L_nuc / L_phot` is
    /// below `Lnuc_div_L_zams_limit` (approximation 2). A stop when the
    /// ratio is needed and was not passed in.
    fn before_zams(&self, t: &Try) -> Result<bool, Ck> {
        let h1 = self.iso("h1").map_or(0.0, |j| t.xc(j).0);
        if h1 <= 0.1 {
            return Ok(false);
        }
        let r = t.lnuc_div_l.ok_or_else(|| {
            Ck::Stop(
                "Lnuc_div_L_zams_limit: L_nuc / L is not passed to the limits"
                    .into(),
            )
        })?;
        Ok(r < self.controls.lnuc_div_l_zams_limit)
    }

    /// `check_dlgP_cntr_change` (`timestep.f90:1394-1412`).
    fn dlg_p_cntr(&self, t: &Try) -> Ck {
        if self.doing_relax {
            return Ck::Set(0.0);
        }
        let Some((new_lp, old_lp)) = t.ln_p_cntr else {
            return Ck::Skip;
        };
        let c = &self.controls;
        zero_first(check_change(
            (new_lp - old_lp) / LN10,
            c.delta_lgp_cntr_limit,
            c.delta_lgp_cntr_hard_limit,
            c.time_delta_coeff,
            t.skip_hard,
            "delta_lgP_cntr",
        ))
    }

    /// `check_dlgT_cntr_change` (`timestep.f90:1369-1391`).
    fn dlg_t_cntr(&self, t: &Try) -> Ck {
        if self.doing_relax {
            return Ck::Set(0.0);
        }
        let c = &self.controls;
        if c.delta_lgt_cntr_limit_only_after_near_zams {
            match self.before_zams(t) {
                Ok(true) => return Ck::Set(0.0),
                Ok(false) => {}
                Err(stop) => return stop,
            }
        }
        let k = t.s1.n_zones() - 1;
        zero_first(check_change(
            (t.s1.ln_t[k] - t.s0.ln_t[k]) / LN10,
            c.delta_lgt_cntr_limit,
            c.delta_lgt_cntr_hard_limit,
            c.time_delta_coeff,
            t.skip_hard,
            "delta_lgT_cntr",
        ))
    }

    /// `check_dlgT_max_change` (`timestep.f90:1311-1339`).
    fn dlg_t_max(&self, t: &Try) -> Ck {
        if self.doing_relax {
            return Ck::Set(0.0);
        }
        let c = &self.controls;
        if c.delta_lgt_max_limit_lgt_min < 0.0 {
            return Ck::Set(0.0);
        }
        if c.delta_lgt_max_limit_only_after_near_zams {
            match self.before_zams(t) {
                Ok(true) => return Ck::Set(0.0),
                Ok(false) => {}
                Err(stop) => return stop,
            }
        }
        if t.ln_t_max < c.delta_lgt_max_limit_lgt_min * LN10 {
            return Ck::Set(0.0);
        }
        zero_first(check_change(
            (t.ln_t_max - ln_t_max(t.s0)) / LN10,
            c.delta_lgt_max_limit,
            c.delta_lgt_max_hard_limit,
            c.time_delta_coeff,
            t.skip_hard,
            "delta_lgT_max",
        ))
    }

    /// `check_dlgT_max_at_high_T_change` (`timestep.f90:1342-1366`).
    fn dlg_t_max_high_t(&self, t: &Try) -> Ck {
        if self.doing_relax {
            return Ck::Set(0.0);
        }
        let c = &self.controls;
        let gate = c.delta_lgt_max_at_high_t_limit_lgt_min;
        if gate < 0.0 || t.ln_t_max < gate * LN10 {
            return Ck::Set(0.0);
        }
        zero_first(check_change(
            (t.ln_t_max - ln_t_max(t.s0)) / LN10,
            c.delta_lgt_max_at_high_t_limit,
            c.delta_lgt_max_at_high_t_hard_limit,
            c.time_delta_coeff,
            t.skip_hard,
            "delta_lgT_max_at_high_T",
        ))
    }

    /// `check_dt_div_min_dr_div_cs` (`timestep.f90:2070-2095`) with
    /// `min_dr_div_cs` (`star/private/star_utils.f90:1488-1541`): the
    /// step over the shortest `dr / (|du| + cs)` of the cells where the
    /// start velocity is at least `min_abs_u_div_cs` of the sound speed
    /// and the velocity jump at least `min_abs_du_div_cs` of it. Without
    /// face or cell velocities MESA's `min_dr_div_cs` is `1d99`; with face
    /// velocities (`v_flag`) the check is not transcribed and stops the
    /// run. `q` of a face is the mass between it and the inner boundary
    /// over the envelope's (`m = M_center + q xmstar`), summed here from the
    /// cell masses. `check_remnant_only_for_dt_div_min_dr_div_cs_limit` is
    /// refused at setup, so MESA's `m(k) > remnant_mass` test never skips.
    fn dt_div_min_dr_div_cs(&self, t: &Try) -> Ck {
        let c = &self.controls;
        if self.doing_relax || c.dt_div_min_dr_div_cs_limit <= 0.0 {
            return Ck::Set(0.0);
        }
        let min_dr_div_cs = match (&t.s0.u, &t.s0.vel) {
            (None, None) => 1e99,
            (u, vel) => {
                // `v_flag` is tested first (`star_utils.f90:1510`); a state
                // holds one of the two.
                let faces = u.is_none();
                let Some(v_start) = u.as_ref().or(vel.as_ref()) else {
                    return Ck::Set(0.0);
                };
                let Some(sound) = self
                    .sound
                    .as_ref()
                    .and_then(|m| m.lock().ok().map(|v| v.clone()))
                else {
                    return Ck::Stop(
                        "dt_div_min_dr_div_cs_limit: the structure passed \
                         no sound speeds"
                            .to_owned(),
                    );
                };
                let s1 = t.s1;
                let nz = s1.n_zones();
                if v_start.len() != nz
                    || sound.cs.len() != nz
                    || (!faces && sound.cs_start.len() != nz)
                    || nz < 3
                {
                    return Ck::Stop(format!(
                        "dt_div_min_dr_div_cs_limit: {} start velocities, \
                         {} and {} sound speeds for {nz} cells",
                        v_start.len(),
                        sound.cs.len(),
                        sound.cs_start.len()
                    ));
                }
                let (plus, div) = if faces {
                    abs_dv_div_cs(v_start, &sound.cs)
                } else {
                    abs_du_div_cs(v_start, &sound.cs, &sound.cs_start)
                };
                // q of every face, from the centre.
                let xmstar: f64 = s1.dm.iter().sum();
                let mstar = s1.inner.m + xmstar;
                let remnant_mass = if c
                    .check_remnant_only_for_dt_div_min_dr_div_cs_limit
                {
                    mstar - crate::report::ejecta_mass_g(s1, crate::consts::G)
                } else {
                    mstar
                };
                let mut q = vec![0.0; nz];
                let mut m_face = vec![0.0; nz];
                let mut acc = 0.0;
                for i in (0..nz).rev() {
                    acc += s1.dm[i];
                    q[i] = acc / xmstar;
                    m_face[i] = s1.inner.m + acc;
                }
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss
                )]
                let k_min = (c.min_k_for_dt_div_min_dr_div_cs_limit.max(1.0)
                    as usize)
                    - 1;
                let mut best = 1e99;
                for i in k_min..nz.saturating_sub(1) {
                    if m_face[i] > remnant_mass {
                        continue;
                    }
                    if q[i] > c.max_q_for_dt_div_min_dr_div_cs_limit {
                        continue;
                    }
                    if q[i] < c.min_q_for_dt_div_min_dr_div_cs_limit {
                        break;
                    }
                    if v_start[i].abs() / sound.cs[i]
                        < c.min_abs_u_div_cs_for_dt_div_min_dr_div_cs_limit
                    {
                        continue;
                    }
                    if div[i]
                        < c.min_abs_du_div_cs_for_dt_div_min_dr_div_cs_limit
                    {
                        continue;
                    }
                    let dr =
                        Exact::exp(s1.ln_r[i]) - Exact::exp(s1.ln_r[i + 1]);
                    // `dr / cs` with face velocities, `dr / (|du| + cs)`
                    // with cell ones.
                    let dt = dr / if faces { sound.cs[i] } else { plus[i] };
                    if dt < best {
                        best = dt;
                    }
                }
                best
            }
        };
        zero_first(check_change(
            t.dt / min_dr_div_cs,
            c.dt_div_min_dr_div_cs_limit,
            c.dt_div_min_dr_div_cs_hard_limit,
            c.time_delta_coeff,
            t.skip_hard,
            "dt_div_min_dr_div_cs",
        ))
    }

    /// `check_dYe_highT_change` (`timestep.f90:1281-1308`) with `ye = sum(X
    /// Z / A) / sum(X)`; upstream never skips this hard limit.
    fn dye_high_t(&self, t: &Try) -> Ck {
        if self.doing_relax {
            return Ck::Set(0.0);
        }
        let (c, sp) = (&self.controls, &*self.species);
        let ye = |s: &State, k: usize| {
            let (mut a, mut b) = (0.0, 0.0);
            for j in 0..sp.n() {
                let x = s.x.get(j, k);
                a += x * sp.z()[j] / sp.a()[j];
                b += x;
            }
            a / b
        };
        let ln_lim = Exact::ln(c.mint_for_hight_ye_limit.max(1e-99));
        let mut mx = 0.0_f64;
        for k in 0..t.s1.n_zones() {
            if t.s1.ln_t[k] < ln_lim {
                continue;
            }
            let d = (ye(t.s1, k) - ye(t.s0, k)).abs();
            if d > mx {
                mx = d;
            }
        }
        zero_first(check_change(
            mx,
            c.delta_ye_hight_limit,
            c.delta_ye_hight_hard_limit,
            c.time_delta_coeff,
            false,
            "delta_Ye_highT",
        ))
    }

    /// `check_dX_div_X_cntr` (`timestep.f90:1484-1516`); `_min` and `_max`
    /// are compared with `X` itself upstream.
    fn dx_div_x_cntr(&self, t: &Try) -> Ck {
        let c = &self.controls;
        let mut mx = -1.0_f64;
        for j in 0..t.s1.x.n_species() {
            let (x, x0) = t.xc(j);
            if x > c.delta_dx_div_x_cntr_max
                || x < c.delta_dx_div_x_cntr_min
                || x <= 0.0
            {
                continue;
            }
            let dx = x - x0;
            if c.delta_dx_div_x_drop_only && dx > 0.0 {
                continue;
            }
            mx = mx.max((dx / x).abs());
        }
        if mx <= 0.0 {
            return Ck::Skip;
        }
        check_change(
            mx,
            c.delta_dx_div_x_cntr_limit,
            c.delta_dx_div_x_cntr_hard_limit,
            c.time_delta_coeff,
            t.skip_hard,
            "delta_dX_div_X_cntr",
        )
    }

    /// The centre `lg X` checks (`timestep.f90:1519-1725`): species `sp`,
    /// with every species of `needs` in the network, is checked while its
    /// centre value is at least `1d-10` and at least that of each species
    /// in `needs`.
    fn lg_x_cntr(
        &self,
        t: &Try,
        sp: &str,
        needs: &[&str],
        (lim, hard, lo, hi, drop_only): LgX,
        msg: &str,
    ) -> Ck {
        let Some(j) = self.iso(sp) else {
            return Ck::Skip;
        };
        let mut floor = 1e-10_f64;
        for n in needs {
            let Some(i) = self.iso(n) else {
                return Ck::Skip;
            };
            floor = floor.max(t.xc(i).0);
        }
        let (x, x0) = t.xc(j);
        if x < floor {
            return Ck::Skip;
        }
        let lg = Exact::log10(x);
        if lg > hi || lg < lo {
            return Ck::Skip;
        }
        let lg0 = safe_log10(x0);
        if drop_only && lg >= lg0 {
            return Ck::Skip;
        }
        check_change(
            lg - lg0,
            lim,
            hard,
            self.controls.time_delta_coeff,
            t.skip_hard,
            msg,
        )
    }

    fn lg_xh_cntr(&self, t: &Try) -> Ck {
        let c = &self.controls;
        let p = (
            c.delta_lg_xh_cntr_limit,
            c.delta_lg_xh_cntr_hard_limit,
            c.delta_lg_xh_cntr_min,
            c.delta_lg_xh_cntr_max,
            c.delta_lg_xh_drop_only,
        );
        self.lg_x_cntr(t, "h1", &[], p, "delta_lg_XH_cntr")
    }

    fn lg_xhe_cntr(&self, t: &Try) -> Ck {
        let c = &self.controls;
        let p = (
            c.delta_lg_xhe_cntr_limit,
            c.delta_lg_xhe_cntr_hard_limit,
            c.delta_lg_xhe_cntr_min,
            c.delta_lg_xhe_cntr_max,
            c.delta_lg_xhe_drop_only,
        );
        self.lg_x_cntr(t, "he4", &["h1"], p, "delta_lg_XHe_cntr")
    }

    fn lg_xc_cntr(&self, t: &Try) -> Ck {
        let c = &self.controls;
        let p = (
            c.delta_lg_xc_cntr_limit,
            c.delta_lg_xc_cntr_hard_limit,
            c.delta_lg_xc_cntr_min,
            c.delta_lg_xc_cntr_max,
            c.delta_lg_xc_drop_only,
        );
        self.lg_x_cntr(t, "c12", &["h1", "he4"], p, "delta_lg_XC_cntr")
    }

    fn lg_xne_cntr(&self, t: &Try) -> Ck {
        let c = &self.controls;
        let p = (
            c.delta_lg_xne_cntr_limit,
            c.delta_lg_xne_cntr_hard_limit,
            c.delta_lg_xne_cntr_min,
            c.delta_lg_xne_cntr_max,
            c.delta_lg_xne_drop_only,
        );
        self.lg_x_cntr(t, "ne20", &["h1", "he4", "c12"], p, "delta_lg_XNe_cntr")
    }

    fn lg_xo_cntr(&self, t: &Try) -> Ck {
        let c = &self.controls;
        let p = (
            c.delta_lg_xo_cntr_limit,
            c.delta_lg_xo_cntr_hard_limit,
            c.delta_lg_xo_cntr_min,
            c.delta_lg_xo_cntr_max,
            c.delta_lg_xo_drop_only,
        );
        self.lg_x_cntr(t, "o16", &["h1", "he4", "c12"], p, "delta_lg_XO_cntr")
    }

    fn lg_xsi_cntr(&self, t: &Try) -> Ck {
        let c = &self.controls;
        let p = (
            c.delta_lg_xsi_cntr_limit,
            c.delta_lg_xsi_cntr_hard_limit,
            c.delta_lg_xsi_cntr_min,
            c.delta_lg_xsi_cntr_max,
            c.delta_lg_xsi_drop_only,
        );
        self.lg_x_cntr(t, "si28", &["h1", "he4", "c12"], p, "delta_lg_XSi_cntr")
    }

    /// The centre `X` checks (`timestep.f90:1728-1881`).
    fn x_cntr(
        &self,
        t: &Try,
        sp: &str,
        (lim, hard, drop_only): (f64, f64, bool),
        msg: &str,
    ) -> Ck {
        let Some(j) = self.iso(sp) else {
            return Ck::Skip;
        };
        let (x, x0) = t.xc(j);
        if drop_only && x >= x0 {
            return Ck::Skip;
        }
        check_change(
            x - x0,
            lim,
            hard,
            self.controls.time_delta_coeff,
            t.skip_hard,
            msg,
        )
    }

    fn xh_cntr(&self, t: &Try) -> Ck {
        let c = &self.controls;
        let p = (
            c.delta_xh_cntr_limit,
            c.delta_xh_cntr_hard_limit,
            c.delta_xh_drop_only,
        );
        self.x_cntr(t, "h1", p, "delta_XH_cntr")
    }

    fn xhe_cntr(&self, t: &Try) -> Ck {
        let c = &self.controls;
        let p = (
            c.delta_xhe_cntr_limit,
            c.delta_xhe_cntr_hard_limit,
            c.delta_xhe_drop_only,
        );
        self.x_cntr(t, "he4", p, "delta_XHe_cntr")
    }

    fn xc_cntr(&self, t: &Try) -> Ck {
        let c = &self.controls;
        let p = (
            c.delta_xc_cntr_limit,
            c.delta_xc_cntr_hard_limit,
            c.delta_xc_drop_only,
        );
        self.x_cntr(t, "c12", p, "delta_XC_cntr")
    }

    fn xne_cntr(&self, t: &Try) -> Ck {
        let c = &self.controls;
        let p = (
            c.delta_xne_cntr_limit,
            c.delta_xne_cntr_hard_limit,
            c.delta_xne_drop_only,
        );
        self.x_cntr(t, "ne20", p, "delta_XNe_cntr")
    }

    fn xo_cntr(&self, t: &Try) -> Ck {
        let c = &self.controls;
        let p = (
            c.delta_xo_cntr_limit,
            c.delta_xo_cntr_hard_limit,
            c.delta_xo_drop_only,
        );
        self.x_cntr(t, "o16", p, "delta_XO_cntr")
    }

    fn xsi_cntr(&self, t: &Try) -> Ck {
        let c = &self.controls;
        let p = (
            c.delta_xsi_cntr_limit,
            c.delta_xsi_cntr_hard_limit,
            c.delta_xsi_drop_only,
        );
        self.x_cntr(t, "si28", p, "delta_XSi_cntr")
    }

    /// `check_delta_mstar` (`timestep.f90:1915-1938`).
    fn dmstar(&self, t: &Try) -> Ck {
        let c = &self.controls;
        let d = Exact::log10(mstar(t.s1) / mstar(t.s0)).abs();
        let lim = c.delta_lg_star_mass_limit * c.time_delta_coeff;
        let hard = c.delta_lg_star_mass_hard_limit * c.time_delta_coeff;
        if hard > 0.0 && !t.skip_hard && d > hard {
            return Ck::Retry("delta_lg_star_mass_hard_limit".into());
        }
        if lim <= 0.0 {
            return Ck::Skip;
        }
        let r = d / lim;
        Ck::Set(if r <= 1.0 { 0.0 } else { r })
    }

    /// `check_delta_mdot` (`star/private/timestep.f90:1884-1912`).
    fn delta_mdot(&self, t: &Try) -> Ck {
        let c = &self.controls;
        let lim = c.delta_mdot_limit * c.time_delta_coeff;
        let hard_lim = c.delta_mdot_hard_limit * c.time_delta_coeff;
        if lim <= 0.0 && hard_lim <= 0.0 {
            return Ck::Skip;
        }
        let dt = t.dt;
        if !(dt > 0.0 && dt.is_finite()) {
            return Ck::Set(0.0);
        }
        let mdot = (mstar(t.s1) - mstar(t.s0)) / dt;
        let mdot_old = match self.prev_mdot.lock() {
            Ok(mut g) => {
                let m = t.s1.model_number;
                let old = match *g {
                    Some((prev_m, prev_old, _prev_cur)) if prev_m == m => {
                        prev_old
                    }
                    Some((_, _, prev_cur)) => prev_cur,
                    None => mdot,
                };
                *g = Some((m, old, mdot));
                old
            }
            Err(_) => return Ck::Stop("delta_mdot: poisoned mutex".into()),
        };
        let denom = c.delta_mdot_atol * (crate::consts::M_SUN / YEAR)
            + c.delta_mdot_rtol * mdot.abs().max(mdot_old.abs());
        if !(denom > 0.0 && denom.is_finite()) {
            return Ck::Set(0.0);
        }
        let delta_mdot = (mdot - mdot_old).abs() / denom;
        if delta_mdot == 0.0 {
            return Ck::Set(0.0);
        }
        if hard_lim > 0.0 && !t.skip_hard && delta_mdot > hard_lim {
            return Ck::Retry("delta_mdot_hard_limit".into());
        }
        if lim <= 0.0 {
            return Ck::Set(0.0);
        }
        let r = delta_mdot / lim;
        Ck::Set(if r <= 1.0 { 0.0 } else { r })
    }

    /// `check_adjust_J_q` (`timestep.f90:1941-1958`): with rotation,
    /// `do_adjust_J_lost` and mass loss in the try, `1 - adjust_J_q`
    /// against `1 - adjust_J_q_limit` and `1 - adjust_J_q_hard_limit`,
    /// the hard limit never skipped (`skip_hard_limit = .false.`, `:1957`);
    /// the ratio is `0` on every early return (`:1948`), and while
    /// [`MesaLimits::doing_relax`] (`:1949`). `delta_lg_star_mass` and
    /// `delta_mdot` come before it, `delta_lgL` after (`:290-308`).
    ///
    /// Departure from MESA (#2409): the two limits are not scaled by
    /// `time_delta_coeff`. `adjust_J_q` is the first face at or below
    /// `min_q_for_adjust_J_lost` (`adjust_mass.f90:1530-1547`), so `1 -
    /// adjust_J_q` never falls below `1 - min_q_for_adjust_J_lost`
    /// (`0.005` by default) however short the step; MESA's scaled limit
    /// (`timestep.f90:1953`, `check_change` `:750`) falls to that floor
    /// at `time_delta_coeff = 0.5` and the step then shrinks without end.
    /// At `time_delta_coeff = 1` the two agree.
    fn adjust_j_q(&self, t: &Try) -> Ck {
        let c = &self.controls;
        // `dt_limit_ratio = 0d0` before every return (`:1948`).
        if self.doing_relax {
            return Ck::Set(0.0);
        }
        let cell = match (&self.adjust_j_q, t.s1.j_rot.is_some()) {
            (_, false) => return Ck::Set(0.0),
            (None, true) => {
                return Ck::Stop(
                    "check_adjust_J_q: the state rotates but the limits \
                     have no adjust_J_q from the mesh"
                        .into(),
                )
            }
            (Some(cell), true) => cell,
        };
        let q = match cell.get(t.s1) {
            Err(m) => return Ck::Stop(format!("check_adjust_J_q: {m}")),
            // `mstar_dot < 0` and `do_adjust_J_lost`, `:1950`.
            Ok(Some((dm, Some(q)))) if dm < 0.0 => q,
            Ok(_) => return Ck::Set(0.0),
        };
        zero_first(check_change(
            1.0 - q,
            1.0 - c.adjust_j_q_limit,
            1.0 - c.adjust_j_q_hard_limit,
            1.0,
            false,
            "check_adjust_J_q",
        ))
    }

    /// `check_delta_lgL` (`timestep.f90:1961-1987`), `L_surf` in Lsun.
    fn dlg_l(&self, t: &Try) -> Ck {
        if self.doing_relax {
            return Ck::Set(0.0);
        }
        let c = &self.controls;
        let (l, l0) = (t.s1.lum[0] / L_SUN, t.s0.lum[0] / L_SUN);
        let d = if l < c.delta_lgl_limit_l_min || l0 <= 0.0 {
            0.0
        } else {
            Exact::log10(l / l0)
        };
        zero_first(check_change(
            d,
            c.delta_lgl_limit,
            c.delta_lgl_hard_limit,
            c.time_delta_coeff,
            t.skip_hard,
            "delta_lgL",
        ))
    }

    /// `check_delta_HR` (`timestep.f90:1990-2020`).
    fn delta_hr(&self, t: &Try) -> Ck {
        let c = &self.controls;
        let [(te, l), (te0, l0)] = t.phot;
        if l0 <= 0.0 || te0 <= 0.0 || l <= 0.0 || te <= 0.0 {
            return Ck::Skip;
        }
        let a = c.delta_hr_ds_l * Exact::log10(l / l0);
        let b = c.delta_hr_ds_teff * Exact::log10(te / te0);
        check_change(
            Exact::sqrt(a * a + b * b),
            c.delta_hr_limit,
            c.delta_hr_hard_limit,
            c.time_delta_coeff,
            t.skip_hard,
            "delta_HR",
        )
    }

    /// `check_dX_nuc_drop` (`timestep.f90:2100-2241`): the largest drop of
    /// a metal (`Z > 2`, `W <= dX_nuc_drop_max_A_limit`, `X >=
    /// dX_nuc_drop_min_X_limit`) that burns, by burning plus the larger
    /// inflow, at most the actual drop.
    fn dx_nuc_drop(&self, t: &Try) -> Ck {
        let c = &self.controls;
        // `timestep.f90:2116`
        #[allow(clippy::float_cmp)] // MESA's own test, exactly zero
        if c.mix_factor == 0.0 && c.dxdt_nuc_factor == 0.0 {
            return Ck::Skip;
        }
        // MESA scales `dxdt_nuc` by the factor (`net.f90:374-378`), so at
        // `0` no species burns down and the largest drop is `0`
        // (`timestep.f90:2196`, `:2149`). The network takes the same
        // factor (`StarConfig::dxdt_nuc_factor`); factors other than 0
        // and 1 are refused at setup.
        #[allow(clippy::float_cmp)]
        if c.dxdt_nuc_factor == 0.0 {
            return Ck::Skip;
        }
        let hard = c.dx_nuc_drop_hard_limit * c.time_delta_coeff;
        let mut lim = c.dx_nuc_drop_limit * c.time_delta_coeff;
        if t.lg_t_max >= 9.45 && c.dx_nuc_drop_limit_at_high_t > 0.0 {
            lim = c.dx_nuc_drop_limit_at_high_t;
        }
        let w = match &self.nuc {
            Some(NucRates::Network(net)) => {
                net.species().iter().map(|s| s.w).collect()
            }
            #[cfg(test)]
            Some(NucRates::Given { w, .. }) => w.clone(),
            None => Vec::new(),
        };
        // Each cell's largest actual drop of a species the check reads:
        // MESA's drop of that cell is at most this.
        let bound = self.nuc_drop_bounds(t, &w);
        let u = bound.iter().fold(0.0_f64, |a, b| a.max(*b));
        let hard_quiet = hard <= 0.0 || t.skip_hard || u <= hard;
        if hard_quiet && (lim <= 0.0 || u <= lim) {
            // The ratio is at most 1 (so 0) and no retry: MESA's verdict.
            return Ck::Skip;
        }
        let (drop, j, k) = match self.nuc_drop_max(t, &w, &bound) {
            Ok(v) => v,
            Err(m) => return Ck::Stop(format!("dX_nuc_drop_limit: {m}")),
        };
        if crate::diag::enabled() && drop > 0.0 {
            crate::diag::set(
                "nuc_drop",
                format!(
                    "{} drops by {drop:e} in cell {k} (actual drops up to \
                     {u:e})",
                    self.species.names()[j]
                ),
            );
        }
        // `timestep.f90:2134-2147`
        if hard > 0.0 && !t.skip_hard && drop > hard {
            return Ck::Retry("dX_nuc_drop_hard_limit".into());
        }
        // `timestep.f90:2149-2156`
        if lim <= 0.0 || drop <= 0.0 {
            return Ck::Skip;
        }
        let min_dt = YEAR * c.dx_nuc_drop_min_yrs_for_dt;
        if t.dt < min_dt {
            return Ck::Skip;
        }
        let r = (drop / lim).min(1.0 * t.dt / min_dt);
        Ck::Set(if r <= 1.0 { 0.0 } else { r })
    }

    /// Whether `check_dX_nuc_drop` reads species `j` (`timestep.f90:
    /// 2170-2189`): `W` at most `dX_nuc_drop_max_A_limit` (the mass
    /// number when no weights are passed) and `Z > 2`.
    fn nuc_drop_reads(&self, w: &[f64], j: usize) -> bool {
        let wj = w.get(j).copied().unwrap_or(self.species.a()[j]);
        wj <= self.controls.dx_nuc_drop_max_a_limit && self.species.z()[j] > 2.0
    }

    /// Each cell's largest actual drop `X_old - X` over the species the
    /// check reads with `X >= dX_nuc_drop_min_X_limit` (0 when none).
    fn nuc_drop_bounds(&self, t: &Try, w: &[f64]) -> Vec<f64> {
        let x_lim = self.controls.dx_nuc_drop_min_x_limit;
        (0..t.s1.n_zones())
            .map(|k| {
                (0..self.species.n())
                    .filter(|&j| self.nuc_drop_reads(w, j))
                    .map(|j| (t.s1.x.get(j, k), t.s0.x.get(j, k)))
                    .filter(|(x, _)| *x >= x_lim)
                    .fold(0.0_f64, |a, (x, x0)| a.max(x0 - x))
            })
            .collect()
    }

    /// MESA's `max_dx_nuc_drop` with its species and cell (0-based), the
    /// `do1` loop (`timestep.f90:2157-2238`) in MESA's order. A cell whose
    /// `bound` cannot exceed the largest drop so far is passed over (the
    /// drop is at most the actual one), so the network is evaluated only
    /// where it can change the result.
    #[allow(clippy::similar_names)] // MESA's flux00 and fluxp1
    fn nuc_drop_max(
        &self,
        t: &Try,
        w: &[f64],
        bound: &[f64],
    ) -> Result<(f64, usize, usize), String> {
        let sig = self
            .face_sig
            .as_ref()
            .and_then(|m| m.lock().ok().map(|v| v.clone()))
            .unwrap_or_default();
        let (s1, nz, sp) = (t.s1, t.s1.n_zones(), self.species.n());
        if sig.len() != nz + 1 {
            return Err(format!(
                "the mixing coefficients hold {} entries for {nz} cells \
                 (nz + 1 needed)",
                sig.len()
            ));
        }
        let mut rates = CellRates::new(self.nuc.as_ref(), s1, sp)?;
        // A cell the split burned this try: MESA's `dxdt_nuc` is the burn's
        // mean rate `(xa - xa_start) / dt` (`struct_burn_mix.f90:
        // 1132-1134`), which the solve leaves alone (`net.f90:159-163`),
        // not the network's rate at the new model.
        let split = self.split_record(t.s0, t.dt)?;
        let mut burn_rate = vec![0.0; sp];
        let x_lim = self.controls.dx_nuc_drop_min_x_limit;
        let mut best = (0.0_f64, 0, 0);
        for k in 0..nz {
            if bound[k] <= best.0 {
                continue;
            }
            let dxdt: &[f64] = match &split {
                Some(r) if r.cells.get(k).copied().unwrap_or(false) => {
                    for (j, v) in burn_rate.iter_mut().enumerate() {
                        *v =
                            (r.x_burned.get(j, k) - r.x_start.get(j, k)) / t.dt;
                    }
                    &burn_rate
                }
                _ => rates.cell(k)?,
            };
            let dt_dm = t.dt / s1.dm[k];
            for (j, &rate) in dxdt.iter().enumerate() {
                let x = s1.x.get(j, k);
                if !self.nuc_drop_reads(w, j) || x < x_lim || rate >= 0.0 {
                    continue;
                }
                let dx_burning = rate * t.dt;
                let flux00 = if k > 0 {
                    -sig[k] * (s1.x.get(j, k - 1) - x)
                } else {
                    0.0
                };
                let fluxp1 = if k + 1 < nz {
                    -sig[k + 1] * (x - s1.x.get(j, k + 1))
                } else {
                    0.0
                };
                let dx_inflow = 0.0_f64.max(fluxp1).max(-flux00) * dt_dm;
                let mut dx_drop = -(dx_burning + dx_inflow);
                let dx = t.s0.x.get(j, k) - x;
                if dx < dx_drop {
                    dx_drop = dx;
                }
                if dx_drop > best.0 {
                    best = (dx_drop, j, k);
                }
            }
        }
        Ok(best)
    }

    /// The model number this try makes (MESA's `model_number` in a try).
    fn try_model(start: &State) -> i64 {
        i64::try_from(start.model_number).map_or(i64::MAX, |m| m + 1)
    }

    /// The next step after a try of `dt` whose slots hold `ratios`, and its
    /// slot (`timestep.f90:323-365` and `timestep_controller`).
    fn next_step(
        &self,
        ratios: &[f64],
        dt: f64,
        end: &State,
        model: i64,
    ) -> (f64, usize, f64) {
        let c = &self.controls;
        // maxloc: the first slot with the largest ratio.
        let mut i_limit = 1;
        for (i, v) in ratios.iter().enumerate().skip(1) {
            if *v > ratios[i_limit] {
                i_limit = i;
            }
        }
        let r = ratios[i_limit].max(1e-10);
        let old = self.old.filter(|_| c.use_dt_low_pass_controller);
        let mut next = filter_dt_next(dt, r, old);
        // With the burning read from its end rate the ratio follows the step,
        // so a step over a limit is followed by one that keeps it; MESA's
        // filter averages with the step before and stays over the limit
        // while a shell narrows (`#2226`, departure, only ever shorter).
        if self.burn_end.is_some() && r > 1.0 {
            next = next.min(dt / r);
        }
        let growth = c.growth_factor(lg_t_max(end));
        // A step recovering from a cut by the response corrector grows to
        // the regrowth's bound, never less than MESA's growth (`#2226`,
        // departure from MESA's `max_timestep_factor`).
        let mut cap = match self.regrowth.as_ref().map(|(r, f)| (r.state(), *f))
        {
            _ if growth <= 0.0 => f64::INFINITY,
            Some((s, f)) if s.target.is_some_and(|t| t > dt) => s
                .cap
                .unwrap_or_else(|| (f * dt).min(s.target.unwrap_or(dt)))
                .max(growth * dt),
            _ => growth * dt,
        };
        // With the two-step rule no step is asked for that its halves would
        // have to take at first order (`#2225`, departure).
        if self.burn_end.is_some() {
            cap = cap.min(crate::physics::BDF2_MAX_RATIO * dt);
        }
        if next > cap {
            next = cap;
            if i_limit == tlim::STRUC {
                i_limit = tlim::MAX_TIMESTEP_FACTOR;
            }
        }
        if c.min_timestep_factor > 0.0 && next < c.min_timestep_factor * dt {
            next = c.min_timestep_factor * dt;
            if i_limit == tlim::STRUC {
                i_limit = tlim::MIN_TIMESTEP_FACTOR;
            }
        }
        // timestep_controller, timestep.f90:39-90, with the largest step
        // of pick_next_timestep, evolve.f90:2051-2058.
        if c.force_timestep > 0.0 {
            return (c.force_timestep, tlim::FORCE_TIMESTEP, r);
        }
        let mut max_dt = if c.max_years_for_timestep > 0.0 {
            let m = YEAR * c.max_years_for_timestep;
            if c.max_timestep > 0.0 && c.max_timestep < m {
                c.max_timestep
            } else {
                m
            }
        } else {
            c.max_timestep
        };
        if max_dt <= 0.0 {
            max_dt = 1e99;
        }
        if next > max_dt {
            next = max_dt;
            i_limit = tlim::MAX_TIMESTEP;
        }
        let hold = self
            .retry_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .hold;
        if hold > model && next > dt {
            next = dt;
            i_limit = tlim::TIMESTEP_HOLD;
        }
        (next, i_limit, r)
    }
}

/// The record of the burning in `tally` when it is that of the try from
/// `start` over `dt` (s) with `len` abundances. Every try is counted, and
/// one without its own record, whose plain change then counts, by reason.
fn burn_end_of_try(
    tally: &crate::safeguards::Safeguards,
    start: &State,
    dt: f64,
    len: usize,
) -> Option<crate::safeguards::BurnEnd> {
    let b = tally.tally().burn_end_last;
    #[allow(clippy::float_cmp)] // the same try, bit for bit
    let missed = if b.excess.is_empty() {
        Some(0)
    } else if b.age != start.age || b.dt != dt {
        Some(1)
    } else if b.excess.len() != len {
        Some(2)
    } else {
        None
    };
    tally.record(|t| {
        t.burn_end_judged += 1;
        if let Some(why) = missed {
            t.burn_end_missed[why] += 1;
            if t.burn_end_missed_models.len()
                < crate::safeguards::BURN_END_MODELS
            {
                t.burn_end_missed_models.push(start.model_number);
            }
        }
    });
    missed.is_none().then_some(b)
}

impl<P: MathPolicy> TimestepLimits<P> for MesaLimits {
    fn limits(
        &mut self,
        start: &State,
        end: &State,
        dt: f64,
        caps: &mut Vec<RailLimit>,
    ) {
        self.verdict = None;
        self.pending = None;
        // A try that holds a truncated split burn is never kept, with or
        // without the limits, on the first model and whatever
        // `skip_hard_limit` says: MESA's documented retry for a burn above
        // `burn_steps_hard_limit` (`timestep.f90:392-399`), which its
        // `netint` never lets fire (`net_burn_support.f90:146-150`,
        // `#2348`).
        match self.split_record(start, dt) {
            Ok(Some(r)) if r.capped_cells > 0 => {
                let factor = self.controls.timestep_factor_for_retries;
                self.last_why = Some(("retry", dt * factor));
                if crate::diag::enabled() {
                    crate::diag::set(
                        "mesa",
                        format!(
                            "retry: num_burn_solver_steps hard limit ({} \
                             cell(s) capped)",
                            r.capped_cells
                        ),
                    );
                }
                self.verdict = Some(LimitVerdict::Retry {
                    control: "num_burn_solver_steps hard limit",
                    dt_factor: factor,
                });
                return;
            }
            Ok(_) => {}
            Err(m) => {
                self.verdict = Some(LimitVerdict::Stop {
                    control: "mesa_timestep_limits",
                    message: m,
                });
                return;
            }
        }
        if !self.enabled {
            return;
        }
        // `do_one_utils.f90:726-736`: retry or warn if |v| or |u| > c.
        let max_v = end
            .vel
            .as_deref()
            .into_iter()
            .flatten()
            .chain(end.u.as_deref().into_iter().flatten())
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if max_v > crate::consts::C_LIGHT {
            if self.retry_for_v_above_clight {
                self.verdict = Some(LimitVerdict::Retry {
                    control: "retry_for_v_above_clight",
                    dt_factor: self
                        .controls
                        .min_timestep_factor
                        .clamp(0.1, 0.5),
                });
                return;
            }
            eprintln!(
                "Warning: maximum velocity exceeds speed of light ({max_v:e} cm/s, model={})",
                end.model_number
            );
        }
        self.pending_powers = self.powers_now();
        self.pending_ln_p_cntr = self.ln_p_cntr_now();
        let model = Self::try_model(start);
        let c = &self.controls;
        let skip_hard = {
            let mut rs =
                self.retry_state.lock().unwrap_or_else(|e| e.into_inner());
            if std::mem::take(&mut self.rejected) {
                // prepare_to_retry, evolve.f90:2266-2275.
                let hold_steps = if std::mem::take(&mut self.neg_xa_rejected) {
                    c.retry_hold.max(c.neg_mass_fraction_hold)
                } else {
                    c.retry_hold
                };
                rs.record_retry(model, hold_steps);
            }
            rs.skip_hard_limits(c, model)
        };
        let factor = c.timestep_factor_for_retries;
        let first = !self.started;
        self.pending_dynamical_model = None;
        let ratios = match self.evaluate(start, end, dt, skip_hard, first) {
            Outcome::Ratios(r) => r,
            Outcome::Retry(m) => {
                self.last_why = Some(("retry", dt * factor));
                if crate::diag::enabled() {
                    crate::diag::set("mesa", format!("retry: {m}"));
                }
                self.verdict = Some(LimitVerdict::Retry {
                    control: "mesa_timestep_limits",
                    dt_factor: factor,
                });
                return;
            }
            Outcome::Stop(m) => {
                self.verdict = Some(LimitVerdict::Stop {
                    control: "mesa_timestep_limits",
                    message: m,
                });
                return;
            }
        };
        let (mut next, i_limit, r) = self.next_step(&ratios, dt, end, model);
        let mut why = why_str(i_limit);
        match self.dynamical_cap(end) {
            Ok(Some(cap)) if cap < next => {
                next = cap;
                why = "dynamical";
                self.pending_dynamical_model =
                    Some(u64::try_from(model).unwrap_or(end.model_number));
            }
            Ok(_) => {}
            Err(m) => {
                self.verdict = Some(LimitVerdict::Stop {
                    control: "mesa_timestep_limits",
                    message: m,
                });
                return;
            }
        }
        self.pending = Some((dt, r));
        self.last_why = Some((why, next));
        self.verdict = Some(LimitVerdict::Keep);
        if crate::diag::enabled() {
            let shown: Vec<String> = ratios
                .iter()
                .enumerate()
                .filter(|(_, v)| **v > 0.0)
                .map(|(i, v)| format!("{}={v:.3}", why_str(i)))
                .collect();
            crate::diag::set(
                "mesa",
                format!(
                    "why {why} next/dt {:.4} {}",
                    next / dt,
                    shown.join(" ")
                ),
            );
        }
        caps.push(RailLimit {
            control: "mesa_timestep_limits",
            max_dt: next,
        });
    }

    fn verdict(&mut self) -> LimitVerdict {
        self.verdict.take().unwrap_or(LimitVerdict::Keep)
    }
}

/// Shared retry-hold state (`timestep_hold` and `model_number_for_last_retry`,
/// `evolve.f90:370, 2266-2275`, `timestep.f90:63, 107-113`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryHold {
    /// `timestep_hold` (a model number).
    pub hold: i64,
    /// `model_number_for_last_retry`.
    pub last_retry_model: i64,
}

impl RetryHold {
    /// Initial state at the start of a run (`evolve.f90:370`).
    pub const INITIAL: Self = Self {
        hold: -111,
        last_retry_model: -1,
    };

    /// Records a retry of `model` with hold length `hold_steps`
    /// (`prepare_to_retry`, `evolve.f90:2266-2275`).
    pub fn record_retry(&mut self, model: i64, hold_steps: f64) {
        self.last_retry_model = model;
        #[allow(clippy::cast_possible_truncation)]
        {
            self.hold = model + hold_steps as i64;
        }
    }

    /// MESA's `skip_hard_limit` condition (`timestep.f90:107-113`), shared by
    /// built-in limits and `other_timestep_limit`.
    #[must_use]
    pub fn skip_hard_limits(self, c: &MesaLimitControls, model: i64) -> bool {
        !c.never_skip_hard_limits
            && (self.hold >= model
                || (c.relax_hard_limits_after_retry
                    && self.last_retry_model == model))
    }
}

#[cfg(test)]
mod tests;
