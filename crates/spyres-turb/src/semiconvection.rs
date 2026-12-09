// SPDX-License-Identifier: GPL-3.0-or-later
//! Semiconvective mixing (`set_semiconvection`, `semiconvection.f90`).
//!
//! Implements Langer, El Eid, & Fricke (1983, 1985) semiconvective mixing
//! diffusivity and temperature-gradient prescriptions:
//! - [`SemiconvectionOption::Langer85GradTIsGradr`]
//!   (`"Langer_85 mixing; gradT = gradr"`): Sets $\nabla_T = \nabla_r$
//!   while using the Langer (1985) chemical diffusivity
//!   $$D_{\mathrm{sc}} = \frac{\alpha_{\mathrm{sc}} K_r}{6 C_P \rho}
//!   \frac{\nabla_r - \nabla_{\mathrm{ad}}}{\nabla_L - \nabla_r}.$$
//! - [`SemiconvectionOption::Langer85`] (`"Langer_85"`): Solves the coupled
//!   radiative + semiconvective luminosity quadratic equation for $\nabla_T$.

use std::str::FromStr;

use spyres_autodiff::f_min_mesa;
use spyres_const::{MixingType, CLIGHT, CRAD, PI};

use crate::{TurbError, TurbOutput, TurbResult, TurbScalar};

/// Semiconvective mixing prescription (`semiconvection_option`).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    serde::Serialize,
    serde::Deserialize,
)]
pub enum SemiconvectionOption {
    /// Langer (1985) diffusivity with $\nabla_T = \nabla_{\mathrm{rad}}$
    /// (`"Langer_85 mixing; gradT = gradr"`).
    Langer85GradTIsGradr,
    /// Full Langer (1985) quadratic solution for $\nabla_T$ (`"Langer_85"`).
    Langer85,
}

impl FromStr for SemiconvectionOption {
    type Err = TurbError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        // Upstream compares case-sensitively with `==`
        // (`turb/private/semiconvection.f90:84,89`), ignoring trailing `' '` only.
        let trimmed = s.trim_end_matches(' ');
        match trimmed {
            "Langer_85 mixing; gradT = gradr" => Ok(Self::Langer85GradTIsGradr),
            "Langer_85" => Ok(Self::Langer85),
            other => {
                Err(TurbError::UnknownSemiconvectionOption(other.to_string()))
            }
        }
    }
}

/// Non-differentiable configuration parameters for [`set_semiconvection`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SemiconvectionParams {
    /// Semiconvective prescription ([`SemiconvectionOption`]).
    pub option: SemiconvectionOption,
    /// Semiconvective efficiency parameter $\alpha_{\mathrm{sc}}$
    /// (dimensionless).
    pub alpha_semiconvection: f64,
    /// Gravitational constant $G$ in $\mathrm{cm^3\,g^{-1}\,s^{-2}}$.
    pub cgrav: f64,
    /// Composition gradient contribution $B = (\phi/\delta)\nabla_\mu$ to
    /// $\nabla_L = \nabla_{\mathrm{ad}} + B$.
    pub gradl_composition_term: f64,
    /// Enclosed mass $m$ at the cell face in $\mathrm{g}$.
    pub m: f64,
}

/// Differentiable thermodynamic and structure inputs for
/// [`set_semiconvection`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SemiconvectionInputs<T> {
    /// Total luminosity $L$ across the face in $\mathrm{erg\,s^{-1}}$.
    pub l: T,
    /// Mixing length $\Lambda$ in $\mathrm{cm}$.
    pub lambda: T,
    /// Temperature $T$ in $\mathrm{K}$.
    pub t: T,
    /// Total pressure $P$ in $\mathrm{dyn\,cm^{-2}}$.
    pub p: T,
    /// Radiation pressure $P_{\mathrm{rad}}$ in $\mathrm{dyn\,cm^{-2}}$.
    pub pr: T,
    /// Gas-to-total pressure ratio $\beta = P_{\mathrm{gas}} / P$.
    pub beta: T,
    /// Rosseland mean opacity $\kappa$ in $\mathrm{cm^2\,g^{-1}}$.
    pub opacity: T,
    /// Mass density $\rho$ in $\mathrm{g\,cm^{-3}}$.
    pub rho: T,
    /// Specific heat at constant pressure $C_P$ in
    /// $\mathrm{erg\,g^{-1}\,K^{-1}}$.
    pub cp: T,
    /// Radiative temperature gradient $\nabla_{\mathrm{rad}}$.
    pub gradr: T,
    /// Adiabatic temperature gradient $\nabla_{\mathrm{ad}}$.
    pub grada: T,
    /// Ledoux temperature gradient $\nabla_L$.
    pub gradl: T,
}

/// Evaluates Langer (1983, 1985) semiconvective mixing (`calc_semiconvection`).
///
/// Supports both scalar `f64` and `DualOrder1<N>` inputs via [`TurbScalar`].
///
/// # Errors
/// Returns [`TurbError`] only if configuration parameters are invalid.
pub fn set_semiconvection<T: TurbScalar>(
    params: &SemiconvectionParams,
    inp: &SemiconvectionInputs<T>,
) -> TurbResult<TurbOutput<T>> {
    let zero = T::from_f64(0.0);
    let rad_cond = (inp.t.pow3().real_mul(4.0 / 3.0 * CRAD * CLIGHT))
        .div_ad(inp.opacity.mul_ad(inp.rho));
    let d = ((rad_cond.real_mul(params.alpha_semiconvection))
        .div_ad(inp.cp.real_mul(6.0).mul_ad(inp.rho))
        .mul_ad(inp.gradr.sub_ad(inp.grada)))
    .div_ad(inp.gradl.sub_ad(inp.gradr));

    // Verbatim `if (D%val <= 0) return` (`turb/private/semiconvection.f90:81`):
    // `NaN <= 0` is false in Fortran, so `NaN` falls through to compute
    // `conv_vel` and `gradT` / `mixing_type`.
    if d.val() <= 0.0 {
        return Ok(TurbOutput {
            gamma: zero,
            grad_t: zero,
            y_face: zero,
            conv_vel: zero,
            d,
            mixing_type: MixingType::NoMixing,
        });
    }

    let conv_vel = (d.real_mul(3.0)).div_ad(inp.lambda);
    match params.option {
        SemiconvectionOption::Langer85GradTIsGradr => {
            let grad_t = inp.gradr;
            let y_face = grad_t.sub_ad(inp.grada);
            Ok(TurbOutput {
                gamma: zero,
                grad_t,
                y_face,
                conv_vel,
                d,
                mixing_type: MixingType::SemiconvectiveMixing,
            })
        }
        SemiconvectionOption::Langer85 => {
            // `turb/private/semiconvection.f90:97`: `min(1d0, alpha_semiconvection)`
            // compiles as `minsd .LC6 (1.0), %xmm0 (alpha_semiconvection)`.
            let alpha = f_min_mesa(params.alpha_semiconvection, 1.0);
            let bc = (inp.beta.real_mul(24.0))
                .real_sub(32.0)
                .sub_ad(inp.beta.mul_ad(inp.beta));
            let lg = (inp
                .pr
                .real_mul(16.0 * PI * CLIGHT * params.m * params.cgrav))
            .div_ad(inp.p.mul_ad(inp.opacity));
            let a0 = lg.real_mul(alpha * params.gradl_composition_term);
            let a1 = (bc.real_mul(2.0).mul_ad(inp.l)).neg_ad();
            let a2 = bc.real_mul(2.0 * alpha).mul_ad(inp.grada).mul_ad(lg);
            let a3 = (bc.real_mul(2.0).mul_ad(inp.gradl).mul_ad(lg)).neg_ad();
            let a4 = a0.real_mul(32.0);
            let a5 = (a0.mul_ad(inp.beta.real_mul(36.0))).neg_ad();
            let a6 = (inp.beta.real_mul(9.0).mul_ad(inp.beta)).mul_ad(a0);
            let a = a1.add_ad(a2).add_ad(a3).add_ad(a4).add_ad(a5).add_ad(a6);
            let b1 = (inp.beta.real_mul(36.0))
                .real_sub(32.0)
                .add_ad(inp.beta.real_mul(9.0).mul_ad(inp.beta));
            let b2 = b1.mul_ad(a0);
            let b3 = (inp.gradl.real_mul(2.0).mul_ad(inp.l))
                .neg_ad()
                .add_ad(inp.grada.real_mul(alpha).mul_ad(inp.grada).mul_ad(lg));
            let b4 = (inp.grada.real_mul(alpha).neg_ad().add_ad(inp.gradl))
                .mul_ad(lg);
            let b5 = b2
                .neg_ad()
                .add_ad(bc.real_mul(2.0).mul_ad(inp.l.add_ad(b4)));
            let b6 = b2.mul_ad(inp.grada).add_ad(bc.mul_ad(b3));
            let b7 = (bc.real_mul(4.0 * (alpha - 2.0)).mul_ad(lg))
                .mul_ad(b6)
                .neg_ad();
            let b = b7.add_ad(b5.mul_ad(b5));
            let div = bc.real_mul(2.0 * (alpha - 2.0)).mul_ad(lg);
            let bsq = b.sqrt();
            let grad_t = (a.add_ad(bsq)).div_ad(div);
            let y_face = grad_t.sub_ad(inp.grada);
            Ok(TurbOutput {
                gamma: zero,
                grad_t,
                y_face,
                conv_vel,
                d,
                mixing_type: MixingType::SemiconvectiveMixing,
            })
        }
    }
}
