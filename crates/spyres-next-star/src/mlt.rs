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
//! grad_L)`, solved in closed form. Then `zeta = min(Gamma^3 / B^3, 1)`,
//! `grad_T = (1 - zeta) grad_rad + zeta grad_L`, the convective velocity is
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

use crate::consts::{A_RAD, C_LIGHT, FOUR_PI, G};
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
    /// `thermohaline_coeff` (default 0) with `thermohaline_option =
    /// 'Kippenhahn'`, the only option ported.
    pub thermohaline_coeff: f64,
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
    /// `minimum_mixing` (`set_min_D_mix`).
    Minimum = 7,
}

/// Which mixing-length theory a face uses (MESA's `MLT_option`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum MltOption {
    /// `'Henyey'` (this crate's default).
    #[default]
    Henyey,
    /// `'Cox'`: the optically thick theory ([`crate::tdc::cox`]).
    Cox,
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
    pub gradr_factor: f64,
}

impl<R> FaceIn<R> {
    /// The same inputs with the factor `g` on the radiative gradient
    /// ([`FaceIn::gradr_factor`]).
    #[must_use]
    pub fn with_gradr_factor(self, g: f64) -> Self {
        Self {
            gradr_factor: g,
            ..self
        }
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
}

/// Evaluates convection at one face with mixing-length parameter `alpha`
/// under the Schwarzschild criterion, with MESA's default Henyey
/// parameters ([`HENYEY_Y`], [`HENYEY_NU`]).
#[must_use]
pub fn mlt<R: Real>(f: &FaceIn<R>, alpha: f64) -> FaceOut<R> {
    mlt_core(f, alpha, (HENYEY_Y, HENYEY_NU), f.grad_ad)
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
/// is convective where that theory says so. MESA's `superad_reduction`,
/// starspots and turbulent pressure are not handled: their controls are
/// refused before a run.
#[must_use]
pub fn mlt_criterion<R: Real>(
    f: &FaceIn<R>,
    conv: &Convection,
    grad_l_comp: f64,
) -> (FaceOut<R>, MixClass) {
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
        MltOption::Henyey => (
            mlt_core(f, conv.alpha, (conv.henyey_y, conv.henyey_nu), grad_l),
            None,
        ),
        MltOption::Cox | MltOption::Tdc(_) => {
            let (grad_rad, h_p) = gradr_hp(f);
            let face = tdc_face(f, grad_rad, h_p, grad_l);
            // No speed cap: MESA's default `max_conv_vel_div_csound =
            // 1d99` (`controls.defaults:3479`).
            let o = cox(&face, conv.alpha, R::cst(conv.alpha) * h_p, 1e99);
            let out = FaceOut {
                grad_rad,
                grad_t: o.grad_t,
                v_c: o.v_c,
                d_mix: o.d_mix,
                h_p,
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
        grav: c(G * f.m) / (f.r * f.r),
        energy: c(0.0),
        m: f.m,
        cgrav: G,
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
                remove_small_d(&mut o, &mut class, limit);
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
            // `set_thermohaline` with `'Kippenhahn'`
            // (`turb/public/turb.f90:66-75`, `turb/private/
            // thermohaline.f90:62-66`, `:91`): `D` from the values only,
            // without derivatives (`D = D_thrm`, a real).
            let (ga, gr) = (f.grad_ad.val(), o.grad_rad.val());
            let dgrad = if ga - gr > 1e-40 { ga - gr } else { 1e-40 };
            let (t, kap, rho, cp) =
                (f.t.val(), f.kap.val(), f.rho.val(), f.cp.val());
            let k_therm =
                4.0 * A_RAD * C_LIGHT * (t * t * t) / (3.0 * kap * rho);
            let d_thrm =
                -3.0 * k_therm / (2.0 * rho * cp) * grad_l_comp / dgrad;
            o.d_mix = c(led.thermohaline_coeff * d_thrm);
            o.grad_t = o.grad_rad;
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
                class = MixClass::Semiconvective;
            }
        }
    }
    remove_small_d(&mut o, &mut class, led.remove_small_d_limit);
    (o, class)
}

/// MESA's `remove_small_D_limit` (`star/private/turb_support.f90:421-429`):
/// a face with `D < limit` or a non-finite `D` is not mixed, with the
/// radiative gradient.
fn remove_small_d<R: Real>(
    o: &mut FaceOut<R>,
    class: &mut MixClass,
    limit: f64,
) {
    let dv = o.d_mix.val();
    if dv < limit || !dv.is_finite() {
        o.grad_t = o.grad_rad;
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
        c(16.0 * crate::consts::PI * C_LIGHT * f.m * G) * pr,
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
/// under Ledoux), and the Henyey parameters `(y, nu)`.
fn mlt_core<R: Real>(
    f: &FaceIn<R>,
    alpha: f64,
    (henyey_y, henyey_nu): (f64, f64),
    grad_l: R,
) -> FaceOut<R> {
    let c = R::cst;
    let t3 = f.t * f.t * f.t;
    let (grad_rad, h_p) = gradr_hp(f);
    let radiative = FaceOut {
        grad_rad,
        grad_t: grad_rad,
        v_c: c(0.0),
        d_mix: c(0.0),
        h_p,
    };
    if grad_rad.val() <= grad_l.val() {
        return radiative;
    }
    let lam = c(alpha) * h_p;
    // `Q = chiT/chiRho` (`turb/private/mlt.f90:76`).
    let q = f.chi_t / f.chi_rho;
    let omega = lam * f.rho * f.kap;
    // `turb/private/mlt.f90:87-90`.
    let (ff1, ff2, ff3, ff4) =
        (1.0 / henyey_nu, 0.5, 8.0 / henyey_y, 1.0 / henyey_y);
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
    let gamma = cubic_root(a0, a0 * b3);
    if gamma.val() <= 0.0 || !gamma.val().is_finite() {
        return radiative;
    }
    let mut zeta = gamma * gamma * gamma / b3;
    if !zeta.val().is_finite() {
        return radiative;
    }
    if zeta.val() > 1.0 {
        zeta = c(1.0);
    }
    let grad_t = (c(1.0) - zeta) * grad_rad + zeta * grad_l;
    let v_c = c(alpha) * (q * f.p / (c(8.0) * f.rho)).sqrt() * gamma / a;
    FaceOut {
        grad_rad,
        grad_t,
        v_c,
        d_mix: v_c * lam / c(3.0),
        h_p,
    }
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
    };
    (out, MixClass::None)
}

/// The radiative gradient and the pressure scale height at a face
/// (module documentation).
fn gradr_hp<R: Real>(f: &FaceIn<R>) -> (R, R) {
    let c = R::cst;
    let g = c(G * f.m) / (f.r * f.r);
    let t2 = f.t * f.t;
    let grad_rad = c(3.0 / (4.0 * FOUR_PI * A_RAD * C_LIGHT * G * f.m))
        * f.kap
        * f.lum
        * f.p
        / (t2 * t2);
    // `gradr_ad*gradr_factor` (`turb_info.f90:134`).
    let grad_rad = if f.gradr_factor.to_bits() == 1.0_f64.to_bits() {
        grad_rad
    } else {
        grad_rad * c(f.gradr_factor)
    };
    let h1 = f.p / (f.rho * g);
    let h2 = (f.p / c(G)).sqrt() / f.rho;
    let h_p = if h2.val() < h1.val() { h2 } else { h1 };
    (grad_rad, h_p)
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
        cubic_root, mlt, mlt_criterion, mlt_criterion_with, Convection,
        Criterion, FaceIn, FaceOut, LedouxMlt, MixClass, MltOption, HENYEY_NU,
        HENYEY_Y,
    };
    use crate::consts::{A_RAD, C_LIGHT, FOUR_PI, G};
    use spyres_next_num::{Exact, Plain, Real};

    type P = Plain<Exact>;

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
            gradr_factor: 1.0,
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
            remove_small_d_limit: 1e-6,
        }),
        schwarzschild_small_d_limit: None,
        henyey_y: HENYEY_Y,
        henyey_nu: HENYEY_NU,
        option: MltOption::Henyey,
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
            gradr_factor: 1.0,
        };
        let mut conv = Convection {
            alpha: 2.0,
            criterion: Criterion::Schwarzschild,
            schwarzschild_small_d_limit: Some(1e-6),
            henyey_y: HENYEY_Y,
            henyey_nu: HENYEY_NU,
            option: MltOption::Henyey,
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
}
