// SPDX-License-Identifier: GPL-3.0-or-later
//! Convection: the Schwarzschild criterion with local mixing-length theory
//! in the form of Henyey, Vardya & Bodenheimer (1965), which allows
//! radiative losses of optically thin convective elements.
//!
//! At a face, `grad_rad = 3 kappa L P / (16 pi a c G m T^4)`. The face is
//! convective where `grad_rad > grad_L` with `grad_L = grad_ad`
//! (Schwarzschild; MESA's default `use_Ledoux_criterion = .false.`).
//!
//! With mixing length `Lambda = alpha H_P`, optical thickness of an element
//! `omega = Lambda rho kappa` and `q = chi_T / chi_rho`, the efficiency
//! parameters are (Henyey et al. 1965, with their `y` and the velocity
//! parameter `nu`; MESA defaults `y = 1/3`, `nu = 8`)
//!
//! `g = 1 + 1 / (y omega^2)`,
//! `a0 = (3/16) (1/2) (8/y) / g` (`9/4` for an optically thick element),
//! `A = 4 c_P sqrt(P q rho / nu) alpha omega g / ((8/y) a c T^3)`,
//!
//! and the convective efficiency `Gamma` is the positive root of
//! `a0 Gamma^3 + Gamma^2 + Gamma - a0 B^3 = 0`, `B^3 = (A^2/a0)(grad_rad -
//! grad_L)`, solved in closed form. Then `zeta = Gamma^3 / B^3` and
//! `grad_T = (1 - zeta) grad_rad + zeta grad_L`, with `1 - zeta = Gamma
//! (Gamma + 1) / (a0 B^3)` formed without the subtraction ([`ZetaForm`],
//! a departure from MESA, #2387), the convective velocity is
//! `v_c = alpha sqrt(q P / (8 rho)) Gamma / A` and the mixing coefficient
//! `D = v_c Lambda / 3`.
//!
//! The pressure scale height is `H_P = min(P / (rho g), sqrt(P / G) / rho)`
//! (MESA's default `alt_scale_height_flag = .true.`, which caps `H_P` near
//! the centre where `g -> 0`).
//!
//! These are the equations MESA's `calc_MLT` solves for
//! `MLT_option = 'Henyey'` (`turb/private/mlt.f90`); this file is written
//! from the equations, not translated. The kernel branches on values
//! (convective or not), which is fine for the dual-number Jacobian but not
//! vectorisable; `P-KERN` owns that.

use spyres_next_num::Real;

use spyres_turb::thermohaline::get_d_thermohaline;
pub use spyres_turb::thermohaline::{DrivingSpecies, ThermohalineOption};

use crate::consts::{A_RAD, C_LIGHT, FOUR_PI};
use crate::tdc::{cox, TdcControls, TdcError, TdcFace, TdcKernel, TdcStep};

/// MESA's default Henyey parameter `y` (`Henyey_MLT_y_param =
/// 0.33333333d0`, `star/defaults/controls.defaults:2441`): the decimal,
/// not `1/3`.
pub const HENYEY_Y: f64 = 0.333_333_33;
/// MESA's default Henyey parameter `nu` (`Henyey_MLT_nu_param`,
/// `controls.defaults:2442`).
pub const HENYEY_NU: f64 = 8.0;

/// Which instability criterion decides where a face is convective.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Criterion {
    /// `grad_rad > grad_ad`.
    Schwarzschild,
    /// `grad_rad > grad_L = grad_ad + B` with MESA's composition term `B`
    /// held over the step (`use_Ledoux_criterion = .true.`), with
    /// semiconvection and thermohaline mixing where the face is stable
    /// ([`mlt_criterion`]).
    Ledoux(LedouxMlt),
}

/// MESA's `semiconvection_option` (`turb/private/semiconvection.f90:84`,
/// `:89`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Semiconvection {
    /// `'Langer_85 mixing; gradT = gradr'` (MESA's default): Langer's `D`,
    /// the radiative gradient.
    #[default]
    GradTIsGradr,
    /// `'Langer_85'`: Langer's `D` and the gradient of the quadratic
    /// luminosity balance.
    Langer85,
}

/// Settings of the Ledoux branch of [`mlt_criterion`], with MESA's
/// defaults (`star/defaults/controls.defaults`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LedouxMlt {
    /// `alpha_semiconvection` (default 0: semiconvective faces are not
    /// mixed).
    pub alpha_semiconvection: f64,
    /// `semiconvection_option`.
    pub semiconvection: Semiconvection,
    /// `thermohaline_coeff` (default 0).
    pub thermohaline_coeff: f64,
    /// `thermohaline_option` (default `'Kippenhahn'`). The other two read
    /// the face's hydrogen fraction and driving species
    /// ([`FaceIn::thermo`]).
    pub thermohaline: ThermohalineOption,
    /// `remove_small_D_limit` (cm^2 s^-1, default `1e-6`): a face with a
    /// smaller `D` is not mixed and takes the radiative gradient
    /// (`star/private/turb_support.f90:421-429`).
    pub remove_small_d_limit: f64,
}

impl Default for LedouxMlt {
    fn default() -> Self {
        Self {
            alpha_semiconvection: 0.0,
            semiconvection: Semiconvection::GradTIsGradr,
            thermohaline_coeff: 0.0,
            thermohaline: ThermohalineOption::Kippenhahn,
            remove_small_d_limit: 1e-6,
        }
    }
}

/// MESA's mixing types (`const/public/const_def.f90:157-169`), with
/// MESA's integer codes, which `remove_mixing_singletons` compares with
/// `max` (`star/private/mix_info.f90:1022`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
#[repr(i8)]
pub enum MixClass {
    /// `no_mixing`.
    #[default]
    None = 0,
    /// `convective_mixing`.
    Convective = 1,
    /// `overshoot_mixing`.
    Overshoot = 2,
    /// `semiconvective_mixing`.
    Semiconvective = 3,
    /// `thermohaline_mixing`.
    Thermohaline = 4,
    /// `rotation_mixing` (`mix_info.f90:293-295`).
    Rotation = 5,
    /// `minimum_mixing` (`set_min_D_mix`).
    Minimum = 7,
    /// `crystallized`: a solid cell's face, held unmixed
    /// (`turb_info.f90:143-152`; [`crate::phase_separation`]).
    Crystallized = -1,
    /// `phase_separation_mixing`: a face inside the region phase
    /// separation mixed this step, held unmixed (`turb_info.f90:154-159`).
    PhaseSeparation = 10,
}

/// Which mixing-length theory a face uses (MESA's `MLT_option`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum MltOption {
    /// `'Henyey'` (this crate's default).
    #[default]
    Henyey,
    /// `'Cox'`: the optically thick theory ([`crate::tdc::cox`]).
    Cox,
    /// `'ML1'`: Bohm-Vitense (1958), Henyey's formula with MESA's
    /// constants `ff1..ff4 = (1/8, 1/2, 24, 0)` (`turb/private/
    /// mlt.f90:91-95`).
    Ml1,
    /// `'ML2'`: Bohm and Cassinelli (1971), `ff1..ff4 = (1, 2, 16, 0)`
    /// (`turb/private/mlt.f90:96-100`).
    Ml2,
    /// `'Mihalas'`: Mihalas (1978) and Kurucz (1979), `ff1..ff4 = (1/8,
    /// 1/2, 16, 2)` (`turb/private/mlt.f90:101-105`).
    Mihalas,
    /// `'none'`: the radiative gradient and no mixing at every face,
    /// before any criterion, semiconvection or thermohaline mixing
    /// (`star/private/turb_support.f90:283-293`).
    Radiative,
    /// `'TDC'` with these settings (their `alpha` is replaced by
    /// [`Convection::alpha`]): time-dependent convection
    /// ([`crate::tdc::tdc`]) at a face with a start speed and a step, and
    /// `'Cox'` at any other face, as MESA falls back
    /// (`star/private/turb_support.f90:229-234`, `turb/private/
    /// mlt.f90:31`, `:77`).
    Tdc(TdcControls),
}

/// Convection settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Convection {
    /// Mixing-length parameter `alpha` (dimensionless).
    pub alpha: f64,
    /// Instability criterion.
    pub criterion: Criterion,
    /// MESA's `remove_small_D_limit` (cm^2 s^-1) under
    /// [`Criterion::Schwarzschild`]: a convective face with a smaller or
    /// non-finite `D` is not mixed and takes the radiative gradient
    /// (`star/private/turb_support.f90:421-429`, which MESA applies under
    /// both criteria; `None`: not applied, the lab's default, where MESA's
    /// default is `1e-6`). Under [`Criterion::Ledoux`],
    /// [`LedouxMlt::remove_small_d_limit`] acts instead.
    pub schwarzschild_small_d_limit: Option<f64>,
    /// Henyey parameter `y` (`Henyey_MLT_y_param`; default [`HENYEY_Y`]).
    pub henyey_y: f64,
    /// Henyey parameter `nu` (`Henyey_MLT_nu_param`; default
    /// [`HENYEY_NU`]).
    pub henyey_nu: f64,
    /// Mixing-length theory (default [`MltOption::Henyey`]).
    pub option: MltOption,
    /// How `1 - zeta` is formed (default [`ZetaForm::Identity`]).
    pub zeta_form: ZetaForm,
}

/// How the Henyey and Cox theories form `1 - zeta`, the factor of
/// `grad_rad - grad_L` in `Y = grad_T - grad_L` ([`grad_t_and_y`]).
///
/// Departure from MESA (#2387): MESA forms `Zeta = exp(3 log Gamma - log
/// B^3)` and `gradT = (1 - Zeta) gradr + Zeta gradL` (`turb/private/
/// mlt.f90:155-156`, `:165-174`, after C&G 14.79-14.80). In efficient
/// convection `Zeta` is `1 - tiny` and `gradr` can be many orders of
/// magnitude above `gradL`, so the difference `1 - Zeta` keeps few
/// correct digits: its relative error is about `1e-16 B^2` in exact
/// `Gamma` (`4e-12` at `B^3 = 1e8`, `3e-8` at `1e20`), and a one-ulp
/// change of the structure moves `grad_T` by up to `1e-3` in a cold
/// interior. At the root of `a0 Gamma^3 + Gamma^2 + Gamma = a0 B^3`,
/// `1 - Gamma^3 / B^3 = Gamma (Gamma + 1) / (a0 B^3)` exactly, a product
/// and a quotient of positive numbers with a relative error of a few ulp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZetaForm {
    /// `1 - zeta = Gamma (Gamma + 1) / (a0 B^3)`, `Y = (1 - zeta)
    /// (grad_rad - grad_L)` and `grad_T = grad_L + Y` (the default).
    #[default]
    Identity,
    /// MESA's subtraction, `zeta = min(Gamma^3 / B^3, 1)`, `grad_T = (1 -
    /// zeta) grad_rad + zeta grad_L` and `Y = grad_T - grad_L`, for
    /// comparison runs.
    Mesa,
}

/// `(grad_T, Y)` at a face where the efficiency cubic `a0 Gamma^3 +
/// Gamma^2 + Gamma = d` (`d = a0 B^3`) has the root `gamma > 0`, in the
/// form `form` ([`ZetaForm`]); `None` where the result is not finite (the
/// caller keeps its radiative state, as MESA's `is_bad(Zeta)` return
/// does, `mlt.f90:169`).
pub(crate) fn grad_t_and_y<R: Real>(
    form: ZetaForm,
    (gamma, d, b3): (R, R, R),
    grad_rad: R,
    grad_l: R,
) -> Option<(R, R)> {
    let c = R::cst;
    match form {
        ZetaForm::Identity => {
            // Departure from MESA (#2387): no clamp at `zeta >= 1`; the
            // identity lies in `(0, 1)` by itself.
            let y = gamma * (gamma + c(1.0)) / d * (grad_rad - grad_l);
            y.val().is_finite().then(|| (grad_l + y, y))
        }
        ZetaForm::Mesa => {
            let zeta = gamma * gamma * gamma / b3;
            if !zeta.val().is_finite() {
                return None;
            }
            let zeta = if zeta.val() > 1.0 { c(1.0) } else { zeta };
            let grad_t = (c(1.0) - zeta) * grad_rad + zeta * grad_l;
            Some((grad_t, grad_t - grad_l))
        }
    }
}

/// Inputs of the convection kernel at one face (CGS).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceIn<R> {
    /// Temperature (K).
    pub t: R,
    /// Density (g cm^-3).
    pub rho: R,
    /// Pressure (dyn cm^-2).
    pub p: R,
    /// Opacity (cm^2 g^-1).
    pub kap: R,
    /// Specific heat at constant pressure (erg g^-1 K^-1).
    pub cp: R,
    /// Adiabatic gradient (dimensionless).
    pub grad_ad: R,
    /// `chi_rho = (d ln P / d ln rho)_T` at the face (dimensionless). MESA
    /// takes `chi_rho` and `chi_T` to the face separately and forms
    /// `chi_T / chi_rho` there (`star/private/turb_support.f90:169-170`,
    /// `turb/private/mlt.f90:76`).
    pub chi_rho: R,
    /// `chi_T = (d ln P / d ln T)_rho` at the face (dimensionless).
    pub chi_t: R,
    /// Mass inside the face (g); a constant.
    pub m: f64,
    /// Radius of the face (cm).
    pub r: R,
    /// Luminosity through the face (erg s^-1).
    pub lum: R,
    /// Factor on the radiative gradient, a constant: `1` without
    /// rotation; with it, MESA's `ft_rot / fp_rot` under
    /// `mlt_use_rotation_correction` (`star/private/turb_info.f90:125-134`,
    /// [`crate::rotation::gradr_factors`]). Every reader of `grad_rad`
    /// takes the corrected one: the instability criterion, `grad_T`, the
    /// time-dependent and the Cox theories, and `no_mixing`.
    pub gradr_factor: R,
    /// Optional starspot tweak applied to the radiative gradient at this face
    /// (`star/private/starspots.f90:41-66`); `None` when inactive.
    pub starspot: Option<StarspotFace>,
    /// Gravitational constant at the face (cm^3 g^-1 s^-2), a constant:
    /// [`crate::consts::G`], or the case's `cgrav(k)` ([`crate::cgrav`]),
    /// which MESA's mixing-length theory reads for the gravity, the
    /// radiative gradient and the scale height (`turb_support.f90`).
    pub cgrav: f64,
    /// The face's composition for thermohaline mixing other than
    /// `'Kippenhahn'` ([`ThermoFace`]); `None` where the caller reads only
    /// `grad_T`, which is the radiative gradient at a thermohaline face
    /// whatever `D` is.
    pub thermo: Option<ThermoFace>,
}

/// The composition MESA's thermohaline options other than `'Kippenhahn'`
/// read at face `k` (`star/private/turb_support.f90:173-174`): the
/// hydrogen fraction of cell `k` (MESA's `XH1 = xa(h1, k)`) and the
/// species driving the inversion (`dominant_iso_for_thermohaline(k)`,
/// [`thermo_faces`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermoFace {
    /// Hydrogen mass fraction of the cell below the face.
    pub xh1: f64,
    /// Charge and mass number of the driving species.
    pub species: DrivingSpecies,
}

/// [`ThermoFace`] of every face of a star with mass fractions `x`
/// (species-major) of species with mass and charge numbers `az` (`(A,
/// Z)`, state order), as MESA's `set_grads` picks the driving species
/// (`star/private/hydro_vars.f90:1099-1117`): at face `k` in `2..nz - 2`
/// the species with the largest `(x[k-2] + x[k-1] - x[k] - x[k+1]) (1 +
/// Z) / A`, the first on ties; faces 0 and 1 take face 2's, the last two
/// faces take face `nz - 3`'s.
///
/// # Errors
///
/// No species with `A = Z = 1` (MESA reads `xa(net_iso(ih1), k)`), fewer
/// than five cells, or no species with a finite value at a face (MESA's
/// `max_cid = 0`, which has no driving species).
pub fn thermo_faces(
    x: &spyres_next_engine::state::SpeciesMajor,
    az: &[(f64, f64)],
) -> Result<Vec<ThermoFace>, String> {
    #[allow(clippy::float_cmp)]
    let h1 = az.iter().position(|&(a, z)| a == 1.0 && z == 1.0).ok_or(
        "thermohaline mixing other than 'Kippenhahn' reads h1, \
                which the network lacks",
    )?;
    let nz = x.n_zones();
    if nz < 5 {
        return Err(format!(
            "thermohaline driving species need five cells, the star has {nz}"
        ));
    }
    let mut dom = vec![None; nz];
    for (k, d) in dom.iter_mut().enumerate().take(nz - 2).skip(2) {
        let mut max_val = -1e99;
        for (j, &(a, z)) in az.iter().enumerate() {
            let xs = x.species(j);
            let val =
                (xs[k - 2] + xs[k - 1] - xs[k] - xs[k + 1]) * (1.0 + z) / a;
            if val > max_val {
                max_val = val;
                *d = Some(DrivingSpecies::new(z, a));
            }
        }
    }
    let (first, last) = (dom[2], dom[nz - 3]);
    dom[0] = first;
    dom[1] = first;
    dom[nz - 2] = last;
    dom[nz - 1] = last;
    let xh = x.species(h1);
    dom.iter()
        .enumerate()
        .map(|(k, d)| {
            let species = d.ok_or_else(|| {
                format!("no thermohaline driving species at face {k}")
            })?;
            Ok(ThermoFace {
                xh1: xh[k],
                species,
            })
        })
        .collect()
}

/// User-configured starspot parameters (`do_starspots`, `fspot`, `xspot`;
/// `star/private/starspots.f90`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Starspots {
    /// Starspot filling factor (`0.0..=1.0`).
    pub fspot: f64,
    /// Starspot temperature contrast (`0.5..=1.0`).
    pub xspot: f64,
}

/// Precomputed per-step starspot inputs for [`gradr_hp`]
/// (`star/private/starspots.f90:41-66`): `fspot` and `pb_i` are held constant
/// while `P` and `gradr` carry AD partials. MESA recomputes `PB_i` on every
/// Newton iterate; here it is fixed at the start of the step for solver
/// smoothness.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StarspotFace {
    /// Starspot filling factor (`fspot`).
    pub fspot: f64,
    /// Magnetic pressure contrast term `PB_i` (dyn cm^-2).
    pub pb_i: f64,
}

/// Surface-flux contrast factor `alp = 1 - fspot + fspot * xspot^4`
/// (`star/private/starspots.f90:78`).
#[must_use]
pub fn starspot_alp(fspot: f64, xspot: f64) -> f64 {
    let x2 = xspot * xspot;
    1.0 - fspot + fspot * (x2 * x2)
}

/// Computes `PB_i = (cgas * rho_0 / mu_0) * (1 - xspot) * Teff_local`
/// (`star/private/starspots.f90:57-61`).
#[must_use]
pub fn starspot_pb_i(
    rho_0: f64,
    mu_0: f64,
    r_0: f64,
    lum_0: f64,
    xspot: f64,
) -> f64 {
    let r2 = r_0 * r_0;
    let teff_local = spyres_math::pow(
        lum_0 / (FOUR_PI * crate::consts::SIGMA_SB * r2),
        0.25,
    );
    (spyres_const::CGAS * rho_0 / mu_0) * (1.0 - xspot) * teff_local
}

/// Applies `starspot_tweak_gradr` (`star/private/starspots.f90:41-66`):
/// `gradr / (fspot * ((P - PB_i)/P)^4 + 1 - fspot)`.
#[must_use]
pub fn starspot_tweak_gradr<R: Real>(p: R, grad_rad: R, s: StarspotFace) -> R {
    let c = R::cst;
    let xspot_of_r = (p - c(s.pb_i)) / p;
    let x2 = xspot_of_r * xspot_of_r;
    let x4 = x2 * x2;
    grad_rad / (x4 * c(s.fspot) + c(1.0 - s.fspot))
}

/// MLT turbulent pressure at face `k > 1` (`dyn cm^-2`,
/// `star/private/star_utils.f90:3426`, `turb_support.f90:247`,
/// `hydro_energy.f90:760`): `factor * vc_old^2 * rho_face / 3`.
///
/// Holds `vc_old` (`mlt_vc_old`) constant with no AD through convective speed;
/// AD propagates only through `rho_face`. Returns `0` when `factor <= 0` or
/// `vc_old <= 0`.
#[must_use]
#[inline]
pub fn mlt_pturb_face<R: Real>(factor: f64, vc_old: f64, rho_face: R) -> R {
    if factor > 0.0 && vc_old > 0.0 {
        R::cst(factor * vc_old * vc_old / 3.0) * rho_face
    } else {
        R::cst(0.0)
    }
}

/// Difference in MLT turbulent pressure across face `k > 1` (`dyn cm^-2`,
/// `star/private/hydro_momentum.f90:232-245`):
/// `factor * vc_old^2 * (rho_out - rho_own) / 3`.
///
/// Holds `vc_old` (`mlt_vc_old`) constant; AD propagates only through
/// `rho_out` and `rho_own`. Returns `0` when `factor <= 0` or `vc_old <= 0`.
#[must_use]
#[inline]
pub fn mlt_d_pturb_face<R: Real>(
    factor: f64,
    vc_old: f64,
    rho_out: R,
    rho_own: R,
) -> R {
    if factor > 0.0 && vc_old > 0.0 {
        R::cst(factor * vc_old * vc_old / 3.0) * (rho_out - rho_own)
    } else {
        R::cst(0.0)
    }
}

/// Adjusts the face adiabatic gradient for MLT turbulent pressure when
/// `include_mlt_Pturb_in_thermodynamic_gradients` is enabled
/// (`star/private/star_utils.f90:3953-3958`):
/// `alpha = pturb / (p * gamma1)`,
/// `grada_face = grada * (p + pturb) / (p * (1 + alpha))`.
#[must_use]
#[inline]
pub fn mlt_pturb_grada_face<R: Real>(
    grad_ad: R,
    p: R,
    gamma1: R,
    pturb: R,
) -> R {
    let alpha = pturb / (p * gamma1);
    grad_ad * (p + pturb) / (p * (R::cst(1.0) + alpha))
}

impl<R> FaceIn<R> {
    /// The same inputs with the gravitational constant `cgrav`
    /// ([`FaceIn::cgrav`]).
    #[must_use]
    pub fn with_cgrav(self, cgrav: f64) -> Self {
        Self { cgrav, ..self }
    }

    /// The same inputs with the factor `g` on the radiative gradient
    /// ([`FaceIn::gradr_factor`]).
    #[must_use]
    pub fn with_gradr_factor(self, g: f64) -> Self
    where
        R: Real,
    {
        Self {
            gradr_factor: R::cst(g),
            ..self
        }
    }

    /// The same inputs with an arbitrary `Real` radiative-gradient factor `g`
    /// ([`FaceIn::gradr_factor`]), carrying partials when `g` depends on
    /// structure unknowns (such as `w_div_wc_flag`).
    #[must_use]
    pub fn with_gradr_factor_val(self, g: R) -> Self {
        Self {
            gradr_factor: g,
            ..self
        }
    }

    /// The same inputs with an optional starspot tweak on `grad_rad`
    /// ([`FaceIn::starspot`]).
    #[must_use]
    pub fn with_starspot(self, starspot: Option<StarspotFace>) -> Self {
        Self { starspot, ..self }
    }

    /// The same inputs with the face's thermohaline composition
    /// ([`FaceIn::thermo`]).
    #[must_use]
    pub fn with_thermo(self, thermo: Option<ThermoFace>) -> Self {
        Self { thermo, ..self }
    }
}

/// Outputs of the convection kernel at one face.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceOut<R> {
    /// Radiative gradient (dimensionless).
    pub grad_rad: R,
    /// Actual temperature gradient `dln T / dln P` (dimensionless).
    pub grad_t: R,
    /// Convective velocity (cm s^-1); zero where radiative.
    pub v_c: R,
    /// Mixing diffusion coefficient (cm^2 s^-1); zero where radiative.
    pub d_mix: R,
    /// Pressure scale height (cm).
    pub h_p: R,
    /// `Y = grad_T - grad_L` as the kernel forms it: under
    /// [`ZetaForm::Identity`] the product that keeps its digits (#2387),
    /// not a difference of two nearly equal gradients; `grad_T - grad_L`
    /// wherever `grad_T` is set otherwise, and `grad_rad - grad_ad` for
    /// [`no_mixing`]. The excess reduction ([`crate::gradt_excess`])
    /// leaves it, as MESA's `adjust_gradT_excess` leaves `Y_face`.
    pub y: R,
}

/// Evaluates convection at one face with mixing-length parameter `alpha`
/// under the Schwarzschild criterion, with MESA's default Henyey
/// parameters ([`HENYEY_Y`], [`HENYEY_NU`]).
#[must_use]
pub fn mlt<R: Real>(f: &FaceIn<R>, alpha: f64) -> FaceOut<R> {
    mlt_core(
        f,
        alpha,
        henyey_ff(HENYEY_Y, HENYEY_NU),
        f.grad_ad,
        ZetaForm::Identity,
    )
    .0
}

/// Henyey's constants `ff1..ff4` from its `(y, nu)`
/// (`turb/private/mlt.f90:87-90`).
fn henyey_ff(y: f64, nu: f64) -> (f64, f64, f64, f64) {
    (1.0 / nu, 0.5, 8.0 / y, 1.0 / y)
}

/// Convection at one face with the criterion of `conv`, and the face's
/// mixing class. `grad_l_comp` is MESA's `gradL_composition_term` at the
/// face, held over the step; it is read only under
/// [`Criterion::Ledoux`].
///
/// Under [`Criterion::Schwarzschild`] this is [`mlt`] with the Henyey
/// parameters of `conv` (bits unchanged at MESA's defaults),
/// with the class convective where `D > 0`. Under [`Criterion::Ledoux`]
/// it follows MESA's `Get_results` (`star/private/turb_support.f90`):
/// mixing-length theory with `grad_L = grad_ad + B` where `grad_rad >
/// grad_L`, convective where `grad_T - grad_L > 0` (`turb/private/
/// mlt.f90`, C&G 14.79); where not convective, thermohaline mixing if
/// `B < 0` and semiconvection if `grad_rad > grad_ad`; then no mixing,
/// with the radiative gradient, where `D < remove_small_D_limit`. Under
/// [`MltOption::Cox`] and [`MltOption::Tdc`] the local theory is `'Cox'`
/// (time-dependent convection takes [`mlt_criterion_with`]), and the face
/// is convective where that theory says so. MESA's `superad_reduction` and
/// turbulent pressure are not handled: their controls are refused before a
/// run.
#[must_use]
pub fn mlt_criterion<R: Real>(
    f: &FaceIn<R>,
    conv: &Convection,
    grad_l_comp: f64,
) -> (FaceOut<R>, MixClass) {
    if conv.option == MltOption::Radiative {
        return no_mixing(f);
    }
    let grad_l = grad_l_of(f, conv, grad_l_comp);
    classify(f, conv, grad_l_comp, grad_l, local_mlt(f, conv, grad_l))
}

/// [`mlt_criterion`] with the face's time-dependent convection context:
/// under [`MltOption::Tdc`], `tdc` (the step's start speed, step and
/// residual scale, and the kernel) selects TDC at this face, and `None`
/// selects MESA's fallback to `'Cox'` (no start speed, no step, or a face
/// the step's mass change moved, `turb_support.f90:46-55`, `:229-234`).
/// Under the other options `tdc` is not read.
///
/// # Errors
///
/// The kernel's [`TdcError`]; MESA fails the solver iteration there
/// (`turb_support.f90:337-340`).
pub fn mlt_criterion_with<R: Real>(
    f: &FaceIn<R>,
    conv: &Convection,
    grad_l_comp: f64,
    tdc: Option<(&TdcStep, TdcKernel<R>)>,
) -> Result<(FaceOut<R>, MixClass), TdcError> {
    if conv.option == MltOption::Radiative {
        return Ok(no_mixing(f));
    }
    let grad_l = grad_l_of(f, conv, grad_l_comp);
    let local = match (conv.option, tdc) {
        (MltOption::Tdc(k), Some((step, kernel))) => {
            let (grad_rad, h_p) = gradr_hp(f);
            let k = TdcControls {
                alpha: conv.alpha,
                ..k
            };
            let o = kernel(&k, step, &tdc_face(f, grad_rad, h_p, grad_l))?;
            let out = FaceOut {
                grad_rad,
                grad_t: o.grad_t,
                v_c: o.v_c,
                d_mix: o.d_mix,
                h_p,
                y: o.y,
            };
            (out, Some(o.convective))
        }
        _ => local_mlt(f, conv, grad_l),
    };
    Ok(classify(f, conv, grad_l_comp, grad_l, local))
}

/// `grad_L`: `grad_ad`, plus the held composition term under
/// [`Criterion::Ledoux`].
fn grad_l_of<R: Real>(f: &FaceIn<R>, conv: &Convection, glc: f64) -> R {
    match conv.criterion {
        Criterion::Schwarzschild => f.grad_ad,
        Criterion::Ledoux(_) => f.grad_ad + R::cst(glc),
    }
}

/// The local theory of `conv.option` at a face (`'TDC'` without its
/// context falls back to `'Cox'`), and the kernel's own verdict on
/// convection where it gives one (`None` for Henyey, whose class
/// [`classify`] decides from the criterion).
fn local_mlt<R: Real>(
    f: &FaceIn<R>,
    conv: &Convection,
    grad_l: R,
) -> (FaceOut<R>, Option<bool>) {
    match conv.option {
        MltOption::Henyey
        | MltOption::Ml1
        | MltOption::Ml2
        | MltOption::Mihalas
        | MltOption::Radiative => {
            // `ff1..ff4` of the option (`turb/private/mlt.f90:86-105`).
            let ff = match conv.option {
                MltOption::Ml1 => (0.125, 0.5, 24.0, 0.0),
                MltOption::Ml2 => (1.0, 2.0, 16.0, 0.0),
                MltOption::Mihalas => (0.125, 0.5, 16.0, 2.0),
                // `'none'` never gets here: the callers return MESA's
                // radiative values first.
                _ => henyey_ff(conv.henyey_y, conv.henyey_nu),
            };
            let (out, y) = mlt_core(f, conv.alpha, ff, grad_l, conv.zeta_form);
            // Under Ledoux the class follows the sign of `Y`; with the
            // identity that is `Y` itself, not `grad_T - grad_L` formed
            // again (#2387).
            let verdict = (conv.zeta_form == ZetaForm::Identity
                && matches!(conv.criterion, Criterion::Ledoux(_)))
            .then(|| y.val() > 0.0);
            (out, verdict)
        }
        MltOption::Cox | MltOption::Tdc(_) => {
            let (grad_rad, h_p) = gradr_hp(f);
            let face = tdc_face(f, grad_rad, h_p, grad_l);
            // No speed cap: MESA's default `max_conv_vel_div_csound =
            // 1d99` (`controls.defaults:3479`).
            let o = cox(
                &face,
                conv.alpha,
                R::cst(conv.alpha) * h_p,
                1e99,
                conv.zeta_form,
            );
            let out = FaceOut {
                grad_rad,
                grad_t: o.grad_t,
                v_c: o.v_c,
                d_mix: o.d_mix,
                h_p,
                y: o.y,
            };
            (out, Some(o.convective))
        }
    }
}

/// The inputs of [`crate::tdc`] at a face: `chi_T` and `chi_rho`, gravity `G m / r^2`, and no `dV`, `Eq_div_w` or specific
/// energy (read only by `TDC_alpha_Pt`, eddy viscosity and the enthalpy
/// flux limiter, which are refused before a run).
fn tdc_face<R: Real>(
    f: &FaceIn<R>,
    grad_rad: R,
    h_p: R,
    grad_l: R,
) -> TdcFace<R> {
    let c = R::cst;
    TdcFace {
        chi_t: f.chi_t,
        chi_rho: f.chi_rho,
        gradr: grad_rad,
        r: f.r,
        p: f.p,
        t: f.t,
        rho: f.rho,
        dv: c(0.0),
        cp: f.cp,
        kap: f.kap,
        hp: h_p,
        gradl: grad_l,
        grada: f.grad_ad,
        eq_div_w: c(0.0),
        grav: c(f.cgrav * f.m) / (f.r * f.r),
        energy: c(0.0),
        m: f.m,
        cgrav: f.cgrav,
    }
}

/// The class of a face from the local theory's output and its verdict
/// (`None`: from the criterion), then MESA's mixing of stable faces and
/// the small-`D` limit.
fn classify<R: Real>(
    f: &FaceIn<R>,
    conv: &Convection,
    grad_l_comp: f64,
    grad_l: R,
    (mut o, verdict): (FaceOut<R>, Option<bool>),
) -> (FaceOut<R>, MixClass) {
    let led = match conv.criterion {
        Criterion::Schwarzschild => {
            let mut class = if verdict.unwrap_or(o.d_mix.val() > 0.0) {
                MixClass::Convective
            } else {
                MixClass::None
            };
            if let Some(limit) = conv.schwarzschild_small_d_limit {
                remove_small_d(&mut o, &mut class, limit, grad_l);
            }
            return (o, class);
        }
        Criterion::Ledoux(l) => l,
    };
    let c = R::cst;
    // `mixing_type = convective_mixing` only where `Y_face > 0`
    // (`turb/private/mlt.f90`, after C&G 14.79).
    let mut class = if verdict.unwrap_or((o.grad_t - grad_l).val() > 0.0) {
        MixClass::Convective
    } else {
        MixClass::None
    };
    let lam = c(conv.alpha) * o.h_p;
    if class == MixClass::None {
        if grad_l_comp < 0.0 {
            // `set_thermohaline` (`turb/public/turb.f90:66-75`,
            // `turb/private/thermohaline.f90:52-101`): `D` from the values
            // only, without derivatives (`D = D_thrm`, a real).
            let (ga, gr) = (f.grad_ad.val(), o.grad_rad.val());
            let (t, kap, rho, cp) =
                (f.t.val(), f.kap.val(), f.rho.val(), f.cp.val());
            let d = match (led.thermohaline, f.thermo) {
                (ThermohalineOption::Kippenhahn, _) => {
                    // `thermohaline.f90:62-66`, `:91`.
                    let dgrad = if ga - gr > 1e-40 { ga - gr } else { 1e-40 };
                    let k_therm =
                        4.0 * A_RAD * C_LIGHT * (t * t * t) / (3.0 * kap * rho);
                    let d_thrm =
                        -3.0 * k_therm / (2.0 * rho * cp) * grad_l_comp / dgrad;
                    led.thermohaline_coeff * d_thrm
                }
                // The frozen engine's `get_D_thermohaline`
                // (`thermohaline.f90:67-90`): Traxler et al. (2011) and
                // Brown et al. (2013).
                (opt, Some(th)) => get_d_thermohaline(
                    opt,
                    ga,
                    gr,
                    t,
                    kap,
                    rho,
                    cp,
                    grad_l_comp,
                    th.species,
                    th.xh1,
                    led.thermohaline_coeff,
                ),
                // No composition: the small-`D` rule below leaves the face
                // unmixed with `grad_T = grad_rad`, the thermohaline
                // face's own `grad_T` ([`FaceIn::thermo`]).
                (_, None) => f64::NAN,
            };
            o.d_mix = c(d);
            o.grad_t = o.grad_rad;
            o.y = o.grad_t - grad_l;
            o.v_c = ad_div(c(3.0) * o.d_mix, lam);
            class = MixClass::Thermohaline;
        } else if o.grad_rad.val() > f.grad_ad.val() {
            // `calc_semiconvection` (`turb/private/semiconvection.f90`).
            // Divisions as MESA's `auto_diff` makes them ([`ad_div`]).
            let t3 = f.t * f.t * f.t;
            let k_rad =
                ad_div(c(4.0 / 3.0 * A_RAD * C_LIGHT) * t3, f.kap * f.rho);
            let d = ad_div(
                ad_div(
                    c(led.alpha_semiconvection) * k_rad,
                    c(6.0) * f.cp * f.rho,
                ) * (o.grad_rad - f.grad_ad),
                grad_l - o.grad_rad,
            );
            // `D` is assigned before `if (D%val <= 0) return`.
            o.d_mix = d;
            if d.val() > 0.0 {
                o.v_c = ad_div(c(3.0) * d, lam);
                o.grad_t = match led.semiconvection {
                    Semiconvection::GradTIsGradr => o.grad_rad,
                    Semiconvection::Langer85 => langer85_grad_t(
                        f,
                        grad_l,
                        grad_l_comp,
                        led.alpha_semiconvection,
                    ),
                };
                o.y = o.grad_t - grad_l;
                class = MixClass::Semiconvective;
            }
        }
    }
    remove_small_d(&mut o, &mut class, led.remove_small_d_limit, grad_l);
    (o, class)
}

/// MESA's `remove_small_D_limit` (`star/private/turb_support.f90:421-429`):
/// a face with `D < limit` or a non-finite `D` is not mixed, with the
/// radiative gradient (and `Y = grad_rad - grad_l`).
fn remove_small_d<R: Real>(
    o: &mut FaceOut<R>,
    class: &mut MixClass,
    limit: f64,
    grad_l: R,
) {
    let dv = o.d_mix.val();
    if dv < limit || !dv.is_finite() {
        o.grad_t = o.grad_rad;
        o.y = o.grad_rad - grad_l;
        o.v_c = R::cst(0.0);
        o.d_mix = R::cst(0.0);
        *class = MixClass::None;
    }
}

/// Langer (1985) temperature gradient of a semiconvective face
/// (`turb/private/semiconvection.f90:96-122`), with `alpha =
/// min(1, alpha_semiconvection)`.
fn langer85_grad_t<R: Real>(
    f: &FaceIn<R>,
    grad_l: R,
    grad_l_comp: f64,
    alpha_semiconvection: f64,
) -> R {
    let c = R::cst;
    let alpha = if alpha_semiconvection < 1.0 {
        alpha_semiconvection
    } else {
        1.0
    };
    // `Pr = crad*pow4(T)/3d0`, `beta = Pg/Ptot` (`star/private/
    // turb_support.f90:253-255`), divided as `auto_diff` divides.
    let pr = c(1.0 / 3.0) * (c(A_RAD) * (f.t * f.t * f.t * f.t));
    let beta = ad_div(f.p - pr, f.p);
    let grada = f.grad_ad;
    let bc = c(32.0) - c(24.0) * beta - beta * beta;
    let lg = ad_div(
        c(16.0 * crate::consts::PI * C_LIGHT * f.m * f.cgrav) * pr,
        f.p * f.kap,
    );
    let a0 = c(alpha * grad_l_comp) * lg;
    let a1 = c(-2.0) * bc * f.lum;
    let a2 = c(2.0 * alpha) * bc * grada * lg;
    let a3 = c(-2.0) * bc * grad_l * lg;
    let a4 = c(32.0) * a0;
    let a5 = c(-36.0) * beta * a0;
    let a6 = c(9.0) * beta * beta * a0;
    let a = a1 + a2 + a3 + a4 + a5 + a6;
    let b1 = c(32.0) - c(36.0) * beta + c(9.0) * beta * beta;
    let b2 = b1 * a0;
    let b3 = c(-2.0) * grad_l * f.lum + c(alpha) * grada * grada * lg;
    let b4 = (c(-alpha) * grada + grad_l) * lg;
    let b5 = -b2 + c(2.0) * bc * (f.lum + b4);
    let b6 = b2 * grada + bc * b3;
    let b7 = c(-4.0 * (alpha - 2.0)) * bc * lg * b6;
    let b = b7 + b5 * b5;
    let div = c(2.0 * (alpha - 2.0)) * bc * lg;
    ad_div(a + b.sqrt(), div)
}

/// `x / y` as MESA's `auto_diff` evaluates it, `x * (1 / y)`
/// (`div_self`, `auto_diff/private/auto_diff_real_1var_order1_module.
/// f90:1074-1080`, and the `star_order1` module alike), so that the
/// semiconvection and thermohaline values match MESA's bit for bit.
#[inline]
fn ad_div<R: Real>(x: R, y: R) -> R {
    x * (R::cst(1.0) / y)
}

/// Mixing-length theory at one face with the gradient `grad_l` that
/// decides instability and bounds `grad_T` (`grad_ad`, or `grad_ad + B`
/// under Ledoux), and the option's constants `ff1..ff4` (Henyey's from
/// its `(y, nu)`, `turb/private/mlt.f90:86-105`).
fn mlt_core<R: Real>(
    f: &FaceIn<R>,
    alpha: f64,
    (ff1, ff2, ff3, ff4): (f64, f64, f64, f64),
    grad_l: R,
    form: ZetaForm,
) -> (FaceOut<R>, R) {
    let c = R::cst;
    let t3 = f.t * f.t * f.t;
    let (grad_rad, h_p) = gradr_hp(f);
    let rad_y = grad_rad - grad_l;
    let radiative = FaceOut {
        grad_rad,
        grad_t: grad_rad,
        v_c: c(0.0),
        d_mix: c(0.0),
        h_p,
        y: rad_y,
    };
    if grad_rad.val() <= grad_l.val() {
        return (radiative, rad_y);
    }
    let lam = c(alpha) * h_p;
    // `Q = chiT/chiRho` (`turb/private/mlt.f90:76`).
    let q = f.chi_t / f.chi_rho;
    let omega = lam * f.rho * f.kap;
    // `ff1..ff4` of the option (`turb/private/mlt.f90:86-105`).
    let gw = c(ff4) / (omega * omega) + c(1.0);
    let a0 = c(3.0 / 16.0 * ff2 * ff3) / gw;
    let a = c(4.0)
        * f.cp
        * (c(ff1) * f.p * q * f.rho).sqrt()
        * c(alpha)
        * omega
        * gw
        / (c(ff3 * A_RAD * C_LIGHT) * t3);
    let b3 = a * a / a0 * (grad_rad - grad_l);
    let d = a0 * b3;
    let gamma = cubic_root(a0, d);
    if gamma.val() <= 0.0 || !gamma.val().is_finite() {
        return (radiative, rad_y);
    }
    let Some((grad_t, y)) =
        grad_t_and_y(form, (gamma, d, b3), grad_rad, grad_l)
    else {
        return (radiative, rad_y);
    };
    let v_c = c(alpha) * (q * f.p / (c(8.0) * f.rho)).sqrt() * gamma / a;
    let out = FaceOut {
        grad_rad,
        grad_t,
        v_c,
        d_mix: v_c * lam / c(3.0),
        h_p,
        y,
    };
    (out, y)
}

/// MESA's `set_no_mixing` at a face (`star/private/turb_info.f90:
/// 291-330`): `gradT = gradr` with its partials, no convective speed and
/// no mixing, class `no_mixing`.
#[must_use]
pub fn no_mixing<R: Real>(f: &FaceIn<R>) -> (FaceOut<R>, MixClass) {
    let (grad_rad, h_p) = gradr_hp(f);
    let out = FaceOut {
        grad_rad,
        grad_t: grad_rad,
        v_c: R::cst(0.0),
        d_mix: R::cst(0.0),
        h_p,
        y: grad_rad - f.grad_ad,
    };
    (out, MixClass::None)
}

/// The radiative gradient and the pressure scale height at a face
/// (module documentation).
fn gradr_hp<R: Real>(f: &FaceIn<R>) -> (R, R) {
    let c = R::cst;
    let g = c(f.cgrav * f.m) / (f.r * f.r);
    let t2 = f.t * f.t;
    let grad_rad = c(3.0 / (4.0 * FOUR_PI * A_RAD * C_LIGHT * f.cgrav * f.m))
        * f.kap
        * f.lum
        * f.p
        / (t2 * t2);
    // `gradr_ad*gradr_factor` (`turb_info.f90:134`).
    let grad_rad = grad_rad * f.gradr_factor;
    let grad_rad = match f.starspot {
        Some(sp) => starspot_tweak_gradr(f.p, grad_rad, sp),
        None => grad_rad,
    };
    let h1 = f.p / (f.rho * g);
    let h2 = (f.p / c(f.cgrav)).sqrt() / f.rho;
    let h_p = if h2.val() < h1.val() { h2 } else { h1 };
    (grad_rad, h_p)
}

/// The luminosity radiation carries per unit temperature gradient at a face
/// (erg s^-1), `K = L / grad_rad` with `grad_rad` as [`gradr_hp`] forms it
/// (its `gradr_factor` and starspot tweak included): `16 pi a c G m T^4 /
/// (3 kap P)` before those factors. It does not depend on `L`, so
/// `K grad_T` is the radiative luminosity for any sign of `L`, zero
/// included.
pub fn radiative_l_per_gradient<R: Real>(f: &FaceIn<R>) -> R {
    // `grad_rad` is proportional to `L`: its value at `L = 1` is `1 / K`.
    let unit = FaceIn {
        lum: R::cst(1.0),
        ..*f
    };
    R::cst(1.0) / gradr_hp(&unit).0
}

/// Positive real root of `a0 x^3 + x^2 + x - d = 0` (`a0, d > 0`), by
/// Cardano's formula in the form that stays real for every `a0 > 0`.
pub(crate) fn cubic_root<R: Real>(a0: R, d: R) -> R {
    let c = R::cst;
    let t = c(3.0) * a0 - c(1.0);
    let f = c(9.0) * a0 - c(2.0) + c(27.0) * a0 * a0 * d;
    let disc = f * f + c(4.0) * t * t * t;
    let f0 = if disc.val() > 0.0 { disc.sqrt() } else { f };
    let s = f + f0;
    let two13 = 1.259_921_049_894_873_2_f64; // 2^(1/3)
    let cardano = if s.val() > 0.0 {
        let f1 = s.pow(c(1.0 / 3.0));
        (c(two13 * two13) * f1 - c(2.0 * two13) * t / f1 - c(2.0))
            / (c(6.0) * a0)
    } else {
        c(f64::NAN)
    };
    // The closed form cancels badly when `d` is small (`x ~ d`); polish
    // with Newton's method on `g(x) = a0 x^3 + x^2 + x - d`, which is
    // increasing and convex for `x > 0`. `min(d, (d / a0)^(1/3))` bounds the
    // root from above, from where Newton converges monotonically.
    let upper = if d.val() < (d / a0).pow(c(1.0 / 3.0)).val() {
        d
    } else {
        (d / a0).pow(c(1.0 / 3.0))
    };
    let mut x = if cardano.val().is_finite()
        && cardano.val() > 0.0
        && cardano.val() <= upper.val()
    {
        cardano
    } else {
        upper
    };
    for _ in 0..6 {
        let g = ((a0 * x + c(1.0)) * x + c(1.0)) * x - d;
        let dg = (c(3.0) * a0 * x + c(2.0)) * x + c(1.0);
        x = x - g / dg;
    }
    x
}

#[cfg(test)]
mod tests {
    use super::{
        cubic_root, mlt, mlt_criterion, mlt_criterion_with, mlt_d_pturb_face,
        mlt_pturb_face, mlt_pturb_grada_face, Convection, Criterion, FaceIn,
        FaceOut, LedouxMlt, MixClass, MltOption, HENYEY_NU, HENYEY_Y,
    };
    use super::{grad_t_and_y, ZetaForm};
    use crate::consts::{A_RAD, C_LIGHT, FOUR_PI, G};
    use crate::dual::Dual;
    use spyres_next_num::{Exact, Plain, Real};

    type P = Plain<Exact>;
    type D3 = Dual<Exact, 3>;

    /// An interior face (T = 1e7 K, rho = 10 g cm^-3, ideal-gas pressure,
    /// `grad_ad = 0.4`) with the luminosity that gives `grad_rad`.
    fn face(grad_rad: f64) -> FaceIn<P> {
        let (t, rho, kap, m) = (1e7, 10.0, 1.0, 1e33);
        let p = rho * 1.380_649e-16 * t / (0.6 * 1.660_539e-24);
        let lum =
            grad_rad * 4.0 * FOUR_PI * A_RAD * C_LIGHT * G * m * t * t * t * t
                / (3.0 * kap * p);
        let c = P::new;
        FaceIn {
            t: c(t),
            rho: c(rho),
            p: c(p),
            kap: c(kap),
            cp: c(3e8),
            grad_ad: c(0.4),
            chi_rho: c(1.0),
            chi_t: c(1.0),
            m,
            r: c(1e10),
            lum: c(lum),
            gradr_factor: c(1.0),
            starspot: None,
            thermo: None,
            cgrav: G,
        }
    }

    fn bits(o: &FaceOut<P>) -> [u64; 5] {
        [o.grad_rad, o.grad_t, o.v_c, o.d_mix, o.h_p].map(|v| v.val().to_bits())
    }

    const LEDOUX: Convection = Convection {
        alpha: 1.8,
        criterion: Criterion::Ledoux(LedouxMlt {
            alpha_semiconvection: 0.0,
            semiconvection: super::Semiconvection::GradTIsGradr,
            thermohaline_coeff: 0.0,
            thermohaline: super::ThermohalineOption::Kippenhahn,
            remove_small_d_limit: 1e-6,
        }),
        schwarzschild_small_d_limit: None,
        henyey_y: HENYEY_Y,
        henyey_nu: HENYEY_NU,
        option: MltOption::Henyey,
        zeta_form: crate::mlt::ZetaForm::Identity,
    };

    #[test]
    fn ledoux_without_composition_term_gives_the_schwarzschild_bits() {
        // A convective and a radiative face: with B = 0 the Ledoux path
        // is the Schwarzschild kernel (D far above remove_small_D_limit
        // or zero), bit for bit, and so is the Schwarzschild criterion.
        for gr in [0.6, 0.3] {
            let f = face(gr);
            let plain = mlt(&f, 1.8);
            let (led, class) = mlt_criterion(&f, &LEDOUX, 0.0);
            assert_eq!(bits(&led), bits(&plain), "grad_rad {gr}");
            let want = if gr > 0.4 {
                MixClass::Convective
            } else {
                MixClass::None
            };
            assert_eq!(class, want);
            let sch = Convection {
                alpha: 1.8,
                criterion: Criterion::Schwarzschild,
                schwarzschild_small_d_limit: None,
                henyey_y: HENYEY_Y,
                henyey_nu: HENYEY_NU,
                option: MltOption::Henyey,
                zeta_form: crate::mlt::ZetaForm::Identity,
            };
            let (s, sc) = mlt_criterion(&f, &sch, 0.25);
            assert_eq!(bits(&s), bits(&plain));
            assert_eq!(sc, want);
        }
        assert!(mlt(&face(0.6), 1.8).d_mix.val() > 1e6);
    }

    #[test]
    fn schwarzschild_small_d_limit_unmixes_only_faces_below_it() {
        // MESA's remove_small_D_limit under Schwarzschild
        // (turb_support.f90:421-429): at MESA's default 1e-6 a convective
        // face keeps every bit; a limit above its D makes it radiative.
        let f = face(0.6);
        let plain = mlt(&f, 1.8);
        let with = |limit| Convection {
            alpha: 1.8,
            criterion: Criterion::Schwarzschild,
            schwarzschild_small_d_limit: Some(limit),
            henyey_y: HENYEY_Y,
            henyey_nu: HENYEY_NU,
            option: MltOption::Henyey,
            zeta_form: crate::mlt::ZetaForm::Identity,
        };
        let (o, class) = mlt_criterion(&f, &with(1e-6), 0.0);
        assert_eq!(bits(&o), bits(&plain));
        assert_eq!(class, MixClass::Convective);
        let (o, class) = mlt_criterion(&f, &with(1e30), 0.0);
        assert_eq!(class, MixClass::None);
        assert_eq!(o.d_mix.val(), 0.0);
        assert_eq!(o.v_c.val(), 0.0);
        assert_eq!(o.grad_t.val().to_bits(), plain.grad_rad.val().to_bits());
        assert_eq!(o.grad_rad.val().to_bits(), plain.grad_rad.val().to_bits());
    }

    #[test]
    fn composition_term_above_the_superadiabatic_excess_stops_convection() {
        // grad_rad = 0.6 > grad_ad = 0.4 convects under Schwarzschild;
        // with B = 0.25, grad_L = 0.65 > grad_rad: no MLT, and with
        // MESA's default alpha_semiconvection = 0 the semiconvective D is
        // zero, so the face is unmixed with grad_T = grad_rad.
        let f = face(0.6);
        let (o, class) = mlt_criterion(&f, &LEDOUX, 0.25);
        assert_eq!(class, MixClass::None);
        assert_eq!(o.d_mix.val().to_bits(), 0.0_f64.to_bits());
        assert_eq!(o.v_c.val().to_bits(), 0.0_f64.to_bits());
        assert_eq!(o.grad_t.val().to_bits(), o.grad_rad.val().to_bits());
        assert_eq!(
            o.grad_rad.val().to_bits(),
            mlt(&f, 1.8).grad_rad.val().to_bits()
        );
    }

    #[test]
    fn composition_term_below_the_excess_keeps_convection_against_grad_l() {
        // B = 0.1 < grad_rad - grad_ad = 0.2: convective, and the MLT
        // runs against grad_L = grad_ad + B, which is the Schwarzschild
        // kernel for a face whose grad_ad is 0.5.
        let f = face(0.6);
        let (o, class) = mlt_criterion(&f, &LEDOUX, 0.1);
        assert_eq!(class, MixClass::Convective);
        let mut g = f;
        g.grad_ad = P::new(0.4) + P::new(0.1);
        assert_eq!(bits(&o), bits(&mlt(&g, 1.8)));
        assert!(o.grad_t.val() > 0.5 && o.grad_t.val() < 0.6);
    }

    #[test]
    fn negative_composition_term_with_zero_thermohaline_coefficient_is_unmixed()
    {
        // A radiative face with B < 0: thermohaline with MESA's default
        // coefficient 0 gives D = 0, removed by remove_small_D_limit.
        let f = face(0.3);
        let (o, class) = mlt_criterion(&f, &LEDOUX, -0.05);
        assert_eq!(class, MixClass::None);
        assert_eq!(o.d_mix.val().to_bits(), 0.0_f64.to_bits());
        assert_eq!(o.grad_t.val().to_bits(), o.grad_rad.val().to_bits());
    }

    #[test]
    fn cubic_root_solves_the_efficiency_cubic() {
        for &a0 in &[0.01, 0.3, 9.0 / 4.0, 40.0] {
            for &d in &[1e-6, 0.5, 3.0, 1e6] {
                let x =
                    cubic_root(Plain::<Exact>::new(a0), Plain::new(d)).val();
                let r = a0 * x * x * x + x * x + x - d;
                assert!(x > 0.0);
                assert!(r.abs() <= 1e-9 * d.max(1.0), "a0={a0} d={d} r={r}");
            }
        }
    }

    #[test]
    fn tdc_at_a_face_is_the_kernel_on_the_face_inputs_and_henyey_is_unchanged()
    {
        use crate::tdc::{tdc, TdcControls, TdcFace, TdcStep};
        let c = P::new;
        // A convective envelope face (CGS).
        let f = FaceIn {
            t: c(2.0e5),
            rho: c(1.0e-3),
            p: c(3.0e10),
            kap: c(50.0),
            cp: c(2.0e9),
            grad_ad: c(0.3),
            chi_rho: c(1.0),
            chi_t: c(1.2),
            m: 2.0e33,
            r: c(5.0e10),
            lum: c(3.8e33),
            gradr_factor: c(1.0),
            starspot: None,
            thermo: None,
            cgrav: G,
        };
        let mut conv = Convection {
            alpha: 2.0,
            criterion: Criterion::Schwarzschild,
            schwarzschild_small_d_limit: Some(1e-6),
            henyey_y: HENYEY_Y,
            henyey_nu: HENYEY_NU,
            option: MltOption::Henyey,
            zeta_form: crate::mlt::ZetaForm::Identity,
        };
        let step = TdcStep {
            dt: 3e10,
            vc_start: 1e5,
            scale: 3.8e33,
            max_conv_vel: 1e99,
            prefer_rad: false,
        };
        let kernel: crate::tdc::TdcKernel<P> = tdc::<P>;
        // Henyey: the context is not read and the bits are mlt_criterion's.
        let (a, ca) = mlt_criterion(&f, &conv, 0.0);
        let (b, cb) =
            mlt_criterion_with(&f, &conv, 0.0, Some((&step, kernel))).unwrap();
        assert_eq!(format!("{a:?}{ca:?}"), format!("{b:?}{cb:?}"));
        // TDC: the kernel's result on the face's own inputs.
        let k = TdcControls::mesa(2.0);
        conv.option = MltOption::Tdc(k);
        let (o, class) =
            mlt_criterion_with(&f, &conv, 0.0, Some((&step, kernel))).unwrap();
        let g = c(G * f.m) / (f.r * f.r);
        let t2 = f.t * f.t;
        let gradr = c(3.0 / (4.0 * FOUR_PI * A_RAD * C_LIGHT * G * f.m))
            * f.kap
            * f.lum
            * f.p
            / (t2 * t2);
        let hp = (f.p / (f.rho * g))
            .val()
            .min(((f.p / c(G)).sqrt() / f.rho).val());
        let face = TdcFace {
            chi_t: f.chi_t,
            chi_rho: f.chi_rho,
            gradr,
            r: f.r,
            p: f.p,
            t: f.t,
            rho: f.rho,
            dv: c(0.0),
            cp: f.cp,
            kap: f.kap,
            hp: c(hp),
            gradl: f.grad_ad,
            grada: f.grad_ad,
            eq_div_w: c(0.0),
            grav: g,
            energy: c(0.0),
            m: f.m,
            cgrav: G,
        };
        let want = tdc(&k, &step, &face).unwrap();
        assert_eq!(o.grad_t.val().to_bits(), want.grad_t.val().to_bits());
        assert_eq!(o.v_c.val().to_bits(), want.v_c.val().to_bits());
        assert_eq!(o.d_mix.val().to_bits(), want.d_mix.val().to_bits());
        assert!(want.v_c.val() > 0.0 && class == MixClass::Convective);
        // Without its context the face falls back to Cox.
        let (x, _) = mlt_criterion_with(&f, &conv, 0.0, None).unwrap();
        let (y, _) = mlt_criterion(&f, &conv, 0.0);
        assert_eq!(x.grad_t.val().to_bits(), y.grad_t.val().to_bits());
        assert_ne!(x.grad_t.val().to_bits(), o.grad_t.val().to_bits());
    }

    /// `a0`, `d = a0 B^3` (as `f64`, the cubic's constant), and the root
    /// `Gamma` and `1 - zeta = Gamma (Gamma + 1) / d` of `a0 x^3 + x^2 + x
    /// = d` at 60 digits (mpmath 1.3.0 `findroot`, printed to 40), for
    /// `B^3 = 1e-6` to `1e27`, optically thick `a0 = 9/4` and the Henyey
    /// `a0` of `omega = 0.7` with MESA's `y = 0.33333333` (#2387).
    const ZETA_TABLE: [(f64, f64, &str, &str); 24] = [
        (
            2.25,
            2.25e-06,
            "0.000002249994937497152560931295197940649497598",
            "0.9999999999886094518865890005873806112309",
        ),
        (
            2.25,
            0.0022500000000000003,
            "0.002244934811483568183547794297193518591935",
            "0.9999886861295016371962310964863200099495",
        ),
        (
            2.25,
            2.25,
            "0.7481356135725337525224674198552511195562",
            "0.5812633377191490229615267717709255215112",
        ),
        (
            2.25,
            2250.0,
            "9.83942987865431404048223184089581508781",
            "0.04740169342915980585064084698281531081619",
        ),
        (
            2.25,
            2250000.0,
            "99.85059182715161416815292320517219810767",
            "0.004475551680026483707082680562228537047989",
        ),
        (
            2.25,
            2250000000.0,
            "999.8517256713576884861450428263215598217",
            "0.0004447570333571836751062119156766573616667",
        ),
        (
            2.25,
            2250000000000.0,
            "9999.851839232022218835454289769951278111",
            "0.00004444757184819168425186392257788269766284",
        ),
        (
            2.25,
            2250000000000000.0,
            "99999.85185058985108638588293576556504275",
            "0.000004444475719996341802158104000534686894716",
        ),
        (
            2.25,
            2.25e+18,
            "999999.8518517256515972836119155302782763",
            "0.0000004444447572014778234806272136502104306633",
        ),
        (
            2.25,
            2.25e+21,
            "9999999.851851839231824614811427797253378",
            "0.00000004444444757201629263831514090947159668677",
        ),
        (
            2.25,
            2.2499999999999998e+24,
            "99999999.85185184804219779182712652659484",
            "0.000000004444444475720164554015414342251423664313",
        ),
        (
            2.25,
            2.25e+27,
            "999999999.851851845974173381375061355888",
            "0.0000000004444444447572016484784804821564489792224",
        ),
        (
            0.3159025792400924,
            3.159025792400924e-07,
            "0.0000003159024794457059113146939690911112519115",
            "0.9999999999999684747090226111482381057277",
        ),
        (
            0.3159025792400924,
            0.0003159025792400924,
            "0.0003158028378581931283306491104551339270437",
            "0.9999999685045306246422356481544892370448",
        ),
        (
            0.3159025792400924,
            0.3159025792400924,
            "0.2490157996557143808290777307330268334384",
            "0.9845588120301612608108396328972354894186",
        ),
        (
            0.3159025792400924,
            315.9025792400924,
            "8.953943350784607165261293351591192631218",
            "0.2821345906520950459772628998466599161293",
        ),
        (
            0.3159025792400924,
            315902.5792400924,
            "98.94543761430335678957190456657209702209",
            "0.03130441380405554798574442761473478242365",
        ),
        (
            0.3159025792400924,
            315902579.2400924,
            "998.9448809272474604269413928043275845841",
            "0.003162018564123540247857873915329418392281",
        ),
        (
            0.3159025792400924,
            315902579240.0924,
            "9998.944828200396596381885173273818330058",
            "0.0003165181394300362991841522290335405374875",
        ),
        (
            0.3159025792400924,
            315902579240092.44,
            "99998.94482295713346451080644736116393039",
            "0.00003165497726768963032309242064096901142945",
        ),
        (
            0.3159025792400924,
            3.159025792400924e+17,
            "999998.9448224331072138890723666115170181",
            "0.000003165529360508654930845313508735560773943",
        ),
        (
            0.3159025792400924,
            3.1590257924009243e+20,
            "9999998.944822380986046081727723039912304",
            "0.0000003165532523887550691687349749016323034877",
        ),
        (
            0.3159025792400924,
            3.159025792400924e+23,
            "99999998.94482237402781217181032025175094",
            "0.00000003165532840225489675242729619148139031179",
        ),
        (
            0.3159025792400924,
            3.159025792400924e+26,
            "999999998.9448223895277770741897295370198",
            "0.00000000316553287185928396112816188915271952934",
        ),
    ];

    fn rel(a: f64, b: f64) -> f64 {
        ((a - b) / b).abs()
    }

    #[test]
    fn cubic_root_and_the_one_minus_zeta_identity_are_at_a_few_ulp_to_b3_1e27()
    {
        let eps = f64::EPSILON;
        let mut mesa_worst = 0.0_f64;
        for &(a0, d, g, omz) in &ZETA_TABLE {
            let (g, omz): (f64, f64) =
                (g.parse().expect("Gamma"), omz.parse().expect("1 - zeta"));
            let gamma = cubic_root(P::new(a0), P::new(d));
            assert!(
                rel(gamma.val(), g) <= 4.0 * eps,
                "Gamma a0={a0} d={d}: {:e}",
                rel(gamma.val(), g)
            );
            // `grad_rad = 1`, `grad_L = 0`: `Y = 1 - zeta`.
            let ys = [ZetaForm::Identity, ZetaForm::Mesa].map(|form| {
                grad_t_and_y(
                    form,
                    (gamma, P::new(d), P::new(d / a0)),
                    P::new(1.0),
                    P::new(0.0),
                )
                .expect("finite")
                .1
                .val()
            });
            assert!(
                rel(ys[0], omz) <= 8.0 * eps,
                "1 - zeta a0={a0} d={d}: {:e}",
                rel(ys[0], omz)
            );
            mesa_worst = mesa_worst.max(rel(ys[1], omz));
        }
        // MESA's subtraction loses about `B` ulp: the reason for the
        // departure (#2387).
        assert!(mesa_worst > 1e-9, "MESA form worst {mesa_worst:e}");
    }

    #[test]
    fn zeta_rounding_to_one_keeps_the_face_convective_with_the_identity() {
        // `B^3 = 1e50`: `Gamma^3 / B^3` rounds to 1 and MESA's clamp
        // leaves `Y = 0`; the identity gives `1 - zeta ~ 1 / (a0 B)`.
        let (a0, b3) = (2.25, 1e50);
        let gamma = cubic_root(P::new(a0), P::new(a0 * b3));
        let y = |form| {
            grad_t_and_y(
                form,
                (gamma, P::new(a0 * b3), P::new(b3)),
                P::new(1e3),
                P::new(0.4),
            )
            .expect("finite")
        };
        let (gt_m, y_m) = y(ZetaForm::Mesa);
        let (gt_i, y_i) = y(ZetaForm::Identity);
        assert!(y_m.val() <= 0.0);
        assert_eq!(gt_m.val().to_bits(), 0.4_f64.to_bits());
        let expect = (1e3 - 0.4) / (a0 * b3.cbrt());
        assert!(y_i.val() > 0.0 && rel(y_i.val(), expect) < 1e-15);
        assert_eq!(gt_i.val().to_bits(), (0.4 + y_i.val()).to_bits());
    }

    /// `Y` of Henyey (`mlt_core`) and Cox (`tdc::cox`) at `face(grad_rad)`
    /// with partials in `(T, L, kap)`.
    fn y_of(grad_rad: f64, x: [f64; 3], cox_kernel: bool) -> D3 {
        let f0 = face(grad_rad);
        let d = |v: f64, i: usize| D3::var(v, i);
        let c = D3::cst;
        let f = FaceIn {
            t: d(x[0], 0),
            rho: c(f0.rho.val()),
            p: c(f0.p.val()),
            kap: d(x[2], 2),
            cp: c(f0.cp.val()),
            grad_ad: c(0.4),
            chi_rho: c(1.0),
            chi_t: c(1.0),
            m: f0.m,
            r: c(f0.r.val()),
            lum: d(x[1], 1),
            gradr_factor: c(1.0),
            starspot: None,
            thermo: None,
            cgrav: G,
        };
        if cox_kernel {
            let (gr, hp) = super::gradr_hp(&f);
            let face = super::tdc_face(&f, gr, hp, f.grad_ad);
            crate::tdc::cox(&face, 1.8, c(1.8) * hp, 1e99, ZetaForm::Identity).y
        } else {
            super::mlt_core(
                &f,
                1.8,
                super::henyey_ff(HENYEY_Y, HENYEY_NU),
                f.grad_ad,
                ZetaForm::Identity,
            )
            .1
        }
    }

    #[test]
    fn identity_partials_of_y_match_central_differences_in_efficient_convection(
    ) {
        for cox_kernel in [false, true] {
            for grad_rad in [0.41, 2.0, 1e3] {
                let f = face(grad_rad);
                let x = [f.t.val(), f.lum.val(), f.kap.val()];
                let y = y_of(grad_rad, x, cox_kernel);
                assert!(y.val() > 0.0);
                for i in 0..3 {
                    let h = 1e-6 * x[i];
                    let (mut xp, mut xm) = (x, x);
                    xp[i] += h;
                    xm[i] -= h;
                    let fd = (y_of(grad_rad, xp, cox_kernel).val()
                        - y_of(grad_rad, xm, cox_kernel).val())
                        / (2.0 * h);
                    assert!(
                        (y.d[i] - fd).abs() <= 1e-6 * fd.abs(),
                        "cox {cox_kernel} grad_rad {grad_rad} partial {i}: \
                         dual {:e} fd {fd:e}",
                        y.d[i]
                    );
                }
            }
        }
    }

    #[test]
    fn the_two_forms_agree_where_mesa_s_keeps_its_digits_and_share_v_c() {
        // MESA's `1 - zeta ~ 1 / (a0 Gamma)` carries an absolute error of a
        // few ulp, so the forms agree to about `eps a0 Gamma` relative
        // (`Gamma ~ 7e5` here).
        let f = face(0.6);
        let (gr, hp) = super::gradr_hp(&f);
        let face = super::tdc_face(&f, gr, hp, f.grad_ad);
        let k =
            |form| crate::tdc::cox(&face, 1.8, P::new(1.8) * hp, 1e99, form);
        let (i, m) = (k(ZetaForm::Identity), k(ZetaForm::Mesa));
        let bound = 8.0 * f64::EPSILON * 2.25 * i.gamma.val();
        assert!(rel(i.y.val(), m.y.val()) <= bound);
        assert!(i.convective && m.convective);
        // `Gamma`, the speed (the TDC start speed) and `D` do not depend
        // on the form.
        for (a, b) in [(i.gamma, m.gamma), (i.v_c, m.v_c), (i.d_mix, m.d_mix)] {
            assert_eq!(a.val().to_bits(), b.val().to_bits());
        }
        let h = |form| {
            super::mlt_core(
                &f,
                1.8,
                super::henyey_ff(HENYEY_Y, HENYEY_NU),
                f.grad_ad,
                form,
            )
        };
        let (hi, hm) = (h(ZetaForm::Identity), h(ZetaForm::Mesa));
        assert!(rel(hi.1.val(), hm.1.val()) <= bound);
        assert_eq!(hi.0.v_c.val().to_bits(), hm.0.v_c.val().to_bits());
    }

    #[test]
    fn mlt_pturb_helpers_match_mesa_and_zero_when_off() {
        assert_eq!(mlt_pturb_face(0.0, 1.0e5, P::new(2.0)).val(), 0.0);
        assert_eq!(
            mlt_d_pturb_face(0.0, 1.0e5, P::new(1.0), P::new(3.0)).val(),
            0.0
        );
        assert_eq!(mlt_pturb_face(1.0, 0.0, P::new(2.0)).val(), 0.0);

        let f = 1.5;
        let vc = 3.0e4;
        let rho_out = P::new(1.0e-3);
        let rho_own = P::new(2.0e-3);
        let rho_face = P::new(1.5e-3);
        let pturb = mlt_pturb_face(f, vc, rho_face);
        let want_p = f * vc * vc * rho_face.val() / 3.0;
        assert!((pturb.val() - want_p).abs() <= 1.0e-12 * want_p);

        let dpturb = mlt_d_pturb_face(f, vc, rho_out, rho_own);
        let want_dp = f * vc * vc * (rho_out.val() - rho_own.val()) / 3.0;
        assert!((dpturb.val() - want_dp).abs() <= 1.0e-12 * want_dp.abs());

        let p = P::new(1.0e6);
        let gamma1 = P::new(5.0 / 3.0);
        let ga = P::new(0.4);
        let ga_adj = mlt_pturb_grada_face(ga, p, gamma1, pturb);
        let alpha = pturb.val() / (p.val() * gamma1.val());
        let want_ga =
            ga.val() * (p.val() + pturb.val()) / (p.val() * (1.0 + alpha));
        assert!((ga_adj.val() - want_ga).abs() <= 1.0e-14);
        assert_eq!(
            mlt_pturb_grada_face(ga, p, gamma1, P::new(0.0)).val(),
            ga.val()
        );
    }
}
