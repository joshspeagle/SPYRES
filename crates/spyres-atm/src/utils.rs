// SPDX-License-Identifier: GPL-3.0-or-later
//! Blackbody relations, Paczynski radiative gradient dilution, and $E_2(x)$
//! exponential integral interpolation (`atm_utils.f90` and `atm_lib.f90`).

use crate::e2_data::{E2_NPAIRS, E2_PAIRS};
use crate::table::AtmTables;
use crate::types::{
    AtmEosCallbackResult, AtmError, ATM_CHIRHO, ATM_CHIT, ATM_CP, ATM_CV,
    ATM_DELTA_R, ATM_DLNKAP_DLND, ATM_DLNKAP_DLNT, ATM_GAMMA1, ATM_GRADA,
    ATM_GRADR, ATM_GRADT, ATM_KAP, ATM_LND, ATM_LNFREE_E, ATM_LNP, ATM_LNPGAS,
    ATM_LNT, ATM_TAU, ATM_XM, NUM_RESULTS_FOR_BUILD_ATM,
};
use spyres_const::{BOLTZ_SIGMA, CLIGHT, CRAD, LN10, PI};
use spyres_eos::{
    I_CHI_RHO, I_CHI_T, I_CP, I_CV, I_GAMMA1, I_GRAD_AD, I_LN_FREE_E, I_LN_PGAS,
};
use spyres_interp1d::{interp_pm, interp_value_and_slope};
use spyres_math::{exp10, pow};
use std::path::Path;

/// Packs one outward-in atmosphere zone record (`build_data` in
/// `atm_t_tau_uniform.f90:541-559` and `atm_t_tau_varying.f90:800-818`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_atm_structure_sgl(
    delta_r: f64,
    ln_p: f64,
    ln_t: f64,
    kap: f64,
    dlnkap_dln_t: f64,
    dlnkap_dln_rho: f64,
    tau: f64,
    gradr: f64,
    eos_res: &AtmEosCallbackResult,
) -> [f64; NUM_RESULTS_FOR_BUILD_ATM] {
    let mut sgl = [0.0_f64; NUM_RESULTS_FOR_BUILD_ATM];
    sgl[ATM_XM] = 0.0;
    sgl[ATM_DELTA_R] = delta_r;
    sgl[ATM_LNP] = ln_p;
    sgl[ATM_LND] = eos_res.ln_rho;
    sgl[ATM_LNT] = ln_t;
    sgl[ATM_GRADT] = gradr;
    sgl[ATM_KAP] = kap;
    sgl[ATM_GAMMA1] = eos_res.res[I_GAMMA1];
    sgl[ATM_GRADA] = eos_res.res[I_GRAD_AD];
    sgl[ATM_CHIT] = eos_res.res[I_CHI_T];
    sgl[ATM_CHIRHO] = eos_res.res[I_CHI_RHO];
    sgl[ATM_CP] = eos_res.res[I_CP];
    sgl[ATM_CV] = eos_res.res[I_CV];
    sgl[ATM_TAU] = tau;
    sgl[ATM_LNFREE_E] = eos_res.res[I_LN_FREE_E];
    sgl[ATM_DLNKAP_DLNT] = dlnkap_dln_t;
    sgl[ATM_DLNKAP_DLND] = dlnkap_dln_rho;
    sgl[ATM_LNPGAS] = eos_res.res[I_LN_PGAS];
    sgl[ATM_GRADR] = gradr;
    sgl
}

/// Computes the blackbody effective temperature $T_{\mathrm{eff}} = (L / (4 \pi R^2 \sigma_{\mathrm{SB}}))^{1/4}$ (`atm_black_body_T`).
#[must_use]
pub fn atm_black_body_t(l: f64, r: f64) -> f64 {
    pow(
        spyres_math::f_div_mesa(
            l,
            spyres_math::f_mul_mesa(
                spyres_math::f_mul_mesa(
                    spyres_math::f_mul_mesa(4.0 * PI, r),
                    r,
                ),
                BOLTZ_SIGMA,
            ),
        ),
        0.25,
    )
}

/// Alias for [`atm_black_body_t`] (`atm_Teff` in `atm_lib.f90`).
#[must_use]
pub fn atm_teff(l: f64, r: f64) -> f64 {
    atm_black_body_t(l, r)
}

/// Computes the emergent luminosity $L = 4 \pi R^2 \sigma_{\mathrm{SB}} T_{\mathrm{eff}}^4$ (`atm_L` in `atm_lib.f90`).
#[must_use]
pub fn atm_l(teff: f64, r: f64) -> f64 {
    use spyres_math::f_mul_mesa;
    // `atm/public/atm_lib.f90:83`; operand order from `atm/make/atm_lib.o`
    // `__atm_lib_MOD_atm_l+0x80..0x9c`: `4*pi*R` lands in the constant's
    // register, then `mulsd %xmm1,%xmm0` puts `R` in the destination, and the
    // running product stays the destination for `boltz_sigma` and each `Teff`.
    // `0 * Inf` (e.g. `R` tiny, `Teff = Inf`) creates the x86 NaN (`#1606`).
    let r_4pi_r = f_mul_mesa(r, f_mul_mesa(4.0 * PI, r));
    let mut l = f_mul_mesa(r_4pi_r, BOLTZ_SIGMA);
    for _ in 0..4 {
        l = f_mul_mesa(l, teff);
    }
    l
}

/// Computes $(T_{\mathrm{eff}}, g)$ from $(L, R, M, G)$ (`eval_Teff_g` in `atm_utils.f90`).
#[must_use]
pub fn eval_teff_g(l: f64, r: f64, m: f64, cgrav: f64) -> (f64, f64) {
    let teff = atm_black_body_t(l, r);
    let g = spyres_math::f_div_mesa(
        spyres_math::f_mul_mesa(cgrav, m),
        spyres_math::f_mul_mesa(r, r),
    );
    (teff, g)
}

/// Computes radiation pressure $P_{\mathrm{rad}} = \tfrac{1}{3} a T^4$ ($\mathrm{dyn\,cm^{-2}}$).
#[must_use]
pub fn radiation_pressure(t: f64) -> f64 {
    spyres_math::f_div_mesa(
        spyres_math::f_mul_mesa(
            spyres_math::f_mul_mesa(
                spyres_math::f_mul_mesa(spyres_math::f_mul_mesa(CRAD, t), t),
                t,
            ),
            t,
        ),
        3.0,
    )
}

/// Evaluates the radiative temperature gradient $\nabla_{\mathrm{rad}}$ including the
/// Paczynski (1969, Acta Astron. 19, 1) optical-depth dilution factor for $\tau < 2/3$
/// (`eval_Paczynski_gradr` in `atm_utils.f90`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn eval_paczynski_gradr(
    t: f64,
    p: f64,
    rho: f64,
    tau: f64,
    kap: f64,
    l: f64,
    m: f64,
    r: f64,
    cgrav: f64,
) -> f64 {
    let prad = radiation_pressure(t);
    let mut gradr = spyres_math::f_div_mesa(
        spyres_math::f_mul_mesa(spyres_math::f_mul_mesa(p, kap), l),
        spyres_math::f_mul_mesa(
            spyres_math::f_mul_mesa(
                spyres_math::f_mul_mesa(16.0 * PI * CLIGHT, m),
                cgrav,
            ),
            prad,
        ),
    );
    if tau < 2.0 / 3.0 {
        let s = spyres_math::f_mul_mesa(
            spyres_math::f_div_mesa(
                spyres_math::f_mul_mesa(
                    spyres_math::f_mul_mesa(
                        spyres_math::f_mul_mesa(
                            spyres_math::f_mul_mesa(2.0 * CRAD, t),
                            t,
                        ),
                        t,
                    ),
                    spyres_math::f_sqrt_mesa(r),
                ),
                spyres_math::f_mul_mesa(
                    spyres_math::f_mul_mesa(3.0 * cgrav, m),
                    rho,
                ),
            ),
            pow(spyres_math::f_div_mesa(l, 8.0 * PI * BOLTZ_SIGMA), 0.25),
        );
        let f = spyres_math::f_sub_mesa(1.0, spyres_math::f_mul_mesa(1.5, tau));
        let fs = spyres_math::f_mul_mesa(f, s);
        let dilution_factor = spyres_math::f_div_mesa(
            spyres_math::f_add_mesa(
                spyres_math::f_div_mesa(
                    spyres_math::f_mul_mesa(
                        spyres_math::f_mul_mesa(4.0 * PI * cgrav * CLIGHT, m),
                        fs,
                    ),
                    spyres_math::f_mul_mesa(kap, l),
                ),
                1.0,
            ),
            spyres_math::f_add_mesa(fs, 1.0),
        );
        gradr = spyres_math::f_mul_mesa(dilution_factor, gradr);
    }
    gradr
}

/// Evaluates the second exponential integral $E_2(x)$ and its derivative $dE_2/dx$
/// using the 571-point Steffen monotonic cubic spline of $\log_{10} E_2(x)$
/// (`eval_E2` in `atm_utils.f90`).
///
/// Queries outside the tabulated domain $[0, 30]$ clamp to the nearest
/// boundary knot while retaining the boundary cubic's slope, matching MESA
/// `do_interp_values_and_slopes`, while `NaN` inputs propagate `(NaN, NaN)`.
///
/// # Errors
/// Returns [`AtmError::CallbackError`] if spline evaluation fails.
pub fn eval_e2(x: f64) -> Result<(f64, f64), AtmError> {
    let tables = AtmTables::builtin();
    eval_e2_with_spline(&tables.e2_x, &tables.e2_f, x)
}

/// Evaluates $E_2(x)$ and $dE_2/dx$ against an explicit `(e2_x, e2_f)` Steffen
/// spline (`eval_E2` in `atm/private/atm_utils.f90:143-170`).
///
/// # Errors
/// Returns [`AtmError::CallbackError`] if spline evaluation fails.
pub fn eval_e2_with_spline(
    e2_x: &[f64],
    e2_f: &[[f64; 4]],
    x: f64,
) -> Result<(f64, f64), AtmError> {
    if x.is_nan() {
        // Upstream `interp_1d_misc.f90` + `exp10` preserve sign and payload of
        // quiet NaNs (`0x7FF8...` -> `0x7FF8...`, `0xFFF8...` -> `0xFFF8...`).
        let q = f64::from_bits(x.to_bits() | (1_u64 << 51));
        return Ok((q, q));
    }
    let n = e2_x.len();
    // Out-of-domain queries clamp `x` while evaluating the boundary polynomial slope
    // (`do_interp_values_and_slopes` in `interp_1d_misc.f90`), bypassing `interp_1d`'s zero exterior slope.
    let (val, slope) = if n >= 2 && x < e2_x[0] {
        let c = &e2_f[0];
        (c[0], c[1])
    } else if n >= 2 && x > e2_x[n - 1] {
        let k = n - 2;
        let delta = e2_x[n - 1] - e2_x[k];
        let c = &e2_f[k];
        let val = c[0] + delta * (c[1] + delta * (c[2] + delta * c[3]));
        let slope = c[1] + 2.0 * delta * (c[2] + 1.5 * delta * c[3]);
        (val, slope)
    } else {
        interp_value_and_slope(e2_x, e2_f, x).map_err(|e| {
            AtmError::CallbackError {
                context: "eval_e2",
                detail: e.to_string(),
            }
        })?
    };
    let e2 = exp10(val);
    let de2_dx = slope * LN10 * e2;
    Ok((e2, de2_dx))
}

/// Constructs the 571-point Steffen cubic spline for $\log_{10} E_2(x)$
/// (`create_E2_interpolant` in `atm/private/atm_utils.f90:172-205`).
///
/// # Errors
/// Returns [`AtmError::CallbackError`] if `interp_pm` fails.
pub fn create_e2_interpolant() -> Result<(Vec<f64>, Vec<[f64; 4]>), AtmError> {
    let mut e2_x = Vec::with_capacity(E2_NPAIRS);
    let mut e2_y = Vec::with_capacity(E2_NPAIRS);
    for &[x, y] in &E2_PAIRS {
        e2_x.push(x);
        e2_y.push(y);
    }
    let e2_f =
        interp_pm(&e2_x, &e2_y).map_err(|e| AtmError::CallbackError {
            context: "create_E2_interpolant",
            detail: e.to_string(),
        })?;
    Ok((e2_x, e2_f))
}

/// Initializes atmosphere tables and the $E_2(x)$ interpolant (`init` in
/// `atm/private/atm_utils.f90:44-60`).
///
/// Loads ASCII summary and table files from `atm_data_dir` when provided, or
/// falls back to [`AtmTables::builtin`] when `atm_data_dir` is `None`.
///
/// # Errors
/// Returns [`AtmError`] if ASCII summary/table loading or $E_2$ spline setup fails.
pub fn atm_utils_init(
    atm_data_dir: Option<&Path>,
    use_cache: bool,
) -> Result<AtmTables, AtmError> {
    if let Some(dir) = atm_data_dir {
        AtmTables::from_data_dir(dir, use_cache)
    } else {
        let (e2_x, e2_f) = create_e2_interpolant()?;
        Ok(AtmTables {
            e2_x,
            e2_f,
            sets: AtmTables::builtin().sets.clone(),
        })
    }
}
