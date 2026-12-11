// SPDX-License-Identifier: GPL-3.0-or-later
//! Grey irradiated atmosphere boundary condition (`atm_irradiated.f90`).
//!
//! Ports `eval_irradiated` from upstream MESA `atm/private/atm_irradiated.f90`,
//! implementing Eq. 6 of Guillot & Havel (2011, A&A 527, A20) with $E_2(\gamma\tau)$
//! exponential integral interpolation, 0.5-underrelaxed thermal opacity iteration,
//! and implicit temperature derivative correction.

use crate::types::{
    AtmEosCallbackResult, AtmError, AtmIrradiatedOutput, AtmKapCallbackResult,
};
use crate::utils::{eval_e2, eval_teff_g};
use spyres_eos::{I_CHI_RHO, I_CHI_T};
use spyres_math::{f_add_mesa, f_div_mesa, f_mul_mesa, f_sub_mesa};

/// Evaluates one irradiated-atmosphere state (`eval_data`,
/// `atm/private/atm_irradiated.f90:194-332`).
///
/// Every operation that can create a NaN, or where two NaNs can meet, goes
/// through the `spyres-math` SSE helpers in the operand order of
/// `atm/make/atm_irradiated.o` `__atm_irradiated_MOD_eval_data.isra.0`
/// (offsets cited per line), so strict mode gives the reference-build x86
/// NaN bits on every host (`#1606`). gfortran rewrites several products
/// there (`2*a` as `a+a`, `a/2` as `a*0.5`, a negated term as a
/// subtraction); the values are unchanged and the NaN bits follow the object.
#[allow(clippy::too_many_arguments)]
fn eval_irradiated_data(
    t_int: f64,
    g: f64,
    l: f64,
    t_eq: f64,
    p_surf: f64,
    kap: f64,
    kap_v: f64,
    gamma: f64,
    skip_partials: bool,
) -> Result<AtmIrradiatedOutput, AtmError> {
    const TWO_THIRDS: f64 = 2.0 / 3.0;
    // +0x77, +0x80.
    let tau = f_div_mesa(f_mul_mesa(p_surf, kap), g);
    // +0x6f `ja`, +0x91.
    let gamma_eff = if gamma > 0.0 {
        gamma
    } else {
        f_div_mesa(kap_v, kap)
    };
    // +0x95: `tau` is the destination.
    let x = f_mul_mesa(tau, gamma_eff);

    let (e2, de2_dx) = eval_e2(x)?;

    // +0xdf `xorpd`, then `exp`.
    let exp_mx = spyres_math::exp(-x);
    let three_x = f_mul_mesa(x, 3.0); // +0x136
    let three_tau = f_mul_mesa(3.0, tau); // +0x14f
    let tau2 = f_mul_mesa(tau, tau); // +0x159
    let tau_2_3 = f_add_mesa(tau, TWO_THIRDS); // +0x15e
    let t4_int = f_mul_mesa(f_mul_mesa(f_mul_mesa(t_int, t_int), t_int), t_int);
    let t4_eq = f_mul_mesa(f_mul_mesa(f_mul_mesa(t_eq, t_eq), t_eq), t_eq);
    // f_1 = 2*(1 + (x/2 - 1)*exp(-x))*tau/(3*x): +0x1cd..+0x1e5, +0x1f5,
    // +0x1fd, +0x206.
    let f_1_core = f_add_mesa(
        f_mul_mesa(f_sub_mesa(f_mul_mesa(x, 0.5), 1.0), exp_mx),
        1.0,
    );
    let f_1 =
        f_div_mesa(f_mul_mesa(f_add_mesa(f_1_core, f_1_core), tau), three_x);
    // f_2 = 2*x*(1 - tau*tau/2)*E2/(3*tau): +0x1d1, +0x1e9, +0x1f1, +0x1f9,
    // +0x201, +0x20b.
    let one_m_half_tau2 = f_sub_mesa(1.0, f_mul_mesa(0.5, tau2));
    let f_2 = f_div_mesa(
        f_mul_mesa(f_mul_mesa(one_m_half_tau2, f_add_mesa(x, x)), e2),
        three_tau,
    );
    // +0x210..+0x22a.
    let t4 = f_mul_mesa(
        f_add_mesa(
            f_mul_mesa(f_add_mesa(f_add_mesa(f_1, f_2), TWO_THIRDS), t4_eq),
            f_mul_mesa(t4_int, tau_2_3),
        ),
        0.75,
    );
    let ln_t = f_mul_mesa(spyres_math::log(t4), 0.25); // +0x243

    if skip_partials {
        return Ok(AtmIrradiatedOutput {
            kap,
            tau,
            ln_t,
            dln_t_dl: 0.0,
            dln_t_dln_r: 0.0,
            dln_t_dln_m: 0.0,
            dln_t_dln_kap: 0.0,
        });
    }

    // df_1_dtau = (2 + (x - 2)*exp(-x))/(3*x): +0x296..+0x2b0.
    let df_1_dtau = f_div_mesa(
        f_add_mesa(f_mul_mesa(f_sub_mesa(x, 2.0), exp_mx), 2.0),
        three_x,
    );
    // -df_2_dtau = (tau*tau + 2)*x*E2/(3*tau*tau): +0x286, +0x2bb..+0x2cd.
    let neg_df_2_dtau = f_div_mesa(
        f_mul_mesa(f_mul_mesa(f_add_mesa(tau2, 2.0), x), e2),
        f_mul_mesa(three_tau, tau),
    );
    let df_dtau = f_sub_mesa(df_1_dtau, neg_df_2_dtau); // +0x2e1

    let four_t4 = f_mul_mesa(t4, 4.0); // +0x335
                                       // +0x300, +0x31b, +0x331.
    let dln_t_dln_t_int =
        f_div_mesa(f_mul_mesa(f_mul_mesa(0.75, tau_2_3), t4_int), t4);
    // +0x316, +0x31f, +0x323, +0x33d, +0x345.
    let dln_t_dln_tau = f_div_mesa(
        f_mul_mesa(
            f_mul_mesa(f_add_mesa(f_mul_mesa(df_dtau, t4_eq), t4_int), 0.75),
            tau,
        ),
        four_t4,
    );

    // -df_1_dx = (2 - (2 + (2 - x)*x)*exp(-x))*tau/(3*x*x): +0x351..+0x38b.
    let poly = f_add_mesa(f_mul_mesa(f_sub_mesa(2.0, x), x), 2.0);
    let neg_df_1_dx = f_div_mesa(
        f_mul_mesa(f_sub_mesa(2.0, f_mul_mesa(exp_mx, poly)), tau),
        f_mul_mesa(three_x, x),
    );
    // -df_2_dx = (tau*tau - 2)*(E2 + x*dE2_dx)/(3*tau): +0x373, +0x381,
    // +0x395..+0x3a1.
    let neg_df_2_dx = f_div_mesa(
        f_mul_mesa(
            f_sub_mesa(tau2, 2.0),
            f_add_mesa(f_mul_mesa(de2_dx, x), e2),
        ),
        three_tau,
    );
    let df_dx = f_sub_mesa(-neg_df_1_dx, neg_df_2_dx); // +0x3a7, +0x3af
                                                       // +0x3bb..+0x3da.
    let dln_t_dln_x = f_div_mesa(
        f_mul_mesa(f_mul_mesa(df_dx, f_mul_mesa(0.75, t4_eq)), x),
        four_t4,
    );

    // Chain rule with dlnT_int_dln{L,R,M,kap} = (0.25, -0.5, 0, 0),
    // dlntau_dln{L,R,M,kap} = (0, 2, -1, 1), and
    // dlnx_dln{L,R,M,kap} = (0, 2, -1, gamma > 0 ? 1 : 0), as the object
    // evaluates it (+0x3c8..+0x461).
    let tau_term_0 = f_mul_mesa(dln_t_dln_tau, 0.0); // +0x3cc
    let x_term_0 = f_mul_mesa(dln_t_dln_x, 0.0); // +0x3e6
    let t_int_term_0 = f_mul_mesa(dln_t_dln_t_int, 0.0); // +0x431
                                                         // +0x3d4 `cmpltsd` select: `0 < gamma` keeps `dlnT_dlnx` unscaled.
    let x_term_kap = if gamma > 0.0 { dln_t_dln_x } else { x_term_0 };

    // +0x3fe..+0x40a.
    let dln_t_dl = f_div_mesa(
        f_add_mesa(
            f_add_mesa(f_mul_mesa(0.25, dln_t_dln_t_int), tau_term_0),
            x_term_0,
        ),
        l,
    );
    // +0x429..+0x441.
    let dln_t_dln_r = f_add_mesa(
        f_add_mesa(
            f_mul_mesa(-0.5, dln_t_dln_t_int),
            f_add_mesa(dln_t_dln_tau, dln_t_dln_tau),
        ),
        f_add_mesa(dln_t_dln_x, dln_t_dln_x),
    );
    // +0x449..+0x45d.
    let dln_t_dln_m =
        f_sub_mesa(f_sub_mesa(t_int_term_0, dln_t_dln_tau), dln_t_dln_x);
    // +0x459, +0x461.
    let dln_t_dln_kap =
        f_add_mesa(f_add_mesa(dln_t_dln_tau, t_int_term_0), x_term_kap);

    Ok(AtmIrradiatedOutput {
        kap,
        tau,
        ln_t,
        dln_t_dl,
        dln_t_dln_r,
        dln_t_dln_m,
        dln_t_dln_kap,
    })
}

/// Evaluates an irradiated grey atmosphere at fixed surface pressure $P_{\mathrm{surf}}$
/// (`eval_irradiated` in `atm_irradiated.f90`).
///
/// # Errors
/// Returns [`AtmError`] if $L, R, M \le 0$, callbacks fail, or opacity
/// iteration does not converge within `max_iters`.
#[allow(clippy::too_many_arguments)]
pub fn eval_irradiated<E, K>(
    l: f64,
    r: f64,
    m: f64,
    cgrav: f64,
    t_eq: f64,
    p_surf: f64,
    kap_guess: f64,
    kap_v: f64,
    gamma: f64,
    mut eos_proc: E,
    mut kap_proc: K,
    errtol: f64,
    max_iters: usize,
    skip_partials: bool,
) -> Result<AtmIrradiatedOutput, AtmError>
where
    E: FnMut(f64, f64) -> Result<AtmEosCallbackResult, AtmError>,
    K: FnMut(
        f64,
        f64,
        &AtmEosCallbackResult,
    ) -> Result<AtmKapCallbackResult, AtmError>,
{
    if l <= 0.0 || r <= 0.0 || m <= 0.0 {
        return Err(AtmError::InvalidArgument {
            context: "eval_irradiated",
            detail: format!("require L, R, M > 0, got L={l}, R={r}, M={m}"),
        });
    }
    let (t_int, g) = eval_teff_g(l, r, m, cgrav);
    let mut kap = kap_guess;
    let mut out = eval_irradiated_data(
        t_int,
        g,
        l,
        t_eq,
        p_surf,
        kap,
        kap_v,
        gamma,
        skip_partials,
    )?;

    if max_iters == 0 {
        return Ok(out);
    }

    let ln_p = spyres_math::log(p_surf);
    let mut converged = false;
    let mut last_eos = None;
    let mut last_kap = None;

    for _ in 1..=max_iters {
        let eos_res = eos_proc(ln_p, out.ln_t)?;
        let kap_prev = kap;
        let kap_res = kap_proc(eos_res.ln_rho, out.ln_t, &eos_res)?;
        kap = kap_res.kap;

        let err = (kap_prev - kap).abs() / (errtol + errtol * kap);
        last_eos = Some(eos_res);
        last_kap = Some(kap_res);

        if err < 1.0 {
            converged = true;
            out.kap = kap;
            break;
        }

        kap = kap_prev + 0.5 * (kap - kap_prev);
        out = eval_irradiated_data(
            t_int,
            g,
            l,
            t_eq,
            p_surf,
            kap,
            kap_v,
            gamma,
            skip_partials,
        )?;
    }

    if !converged {
        return Err(AtmError::ConvergenceFailed {
            context: "eval_irradiated",
            detail: format!("exceeded max_iters={max_iters}"),
        });
    }

    if !skip_partials {
        let eos_res = last_eos.as_ref().unwrap();
        let kap_res = last_kap.as_ref().unwrap();
        let chi_rho = eos_res.res[I_CHI_RHO];
        let chi_t = eos_res.res[I_CHI_T];
        // Operand order from `atm/make/atm_irradiated.o`
        // `__atm_irradiated_MOD_eval_irradiated+0x60a..+0x664` (#1606).
        let dlnkap_dlnt_p = f_sub_mesa(
            kap_res.dlnkap_dln_t,
            f_div_mesa(f_mul_mesa(kap_res.dlnkap_dln_rho, chi_t), chi_rho),
        );
        let denom =
            f_sub_mesa(1.0, f_mul_mesa(dlnkap_dlnt_p, out.dln_t_dln_kap));
        out.dln_t_dl = f_div_mesa(out.dln_t_dl, denom);
        out.dln_t_dln_r = f_div_mesa(out.dln_t_dln_r, denom);
        out.dln_t_dln_m = f_div_mesa(out.dln_t_dln_m, denom);
        out.dln_t_dln_kap = 0.0;
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_eos::NUM_EOS_BASIC_RESULTS;

    /// The x86 SSE2 default NaN that MESA's reference build creates.
    const X86_DEFAULT_NAN: u64 = 0xFFF8_0000_0000_0000;

    #[test]
    fn infinite_kap_creates_x86_default_nan_in_ln_t() {
        // tau = x = Inf, so (x/2 - 1)*exp(-x) = Inf*0 creates the NaN (#1606).
        let out = eval_irradiated_data(
            5000.0,
            1.0e4,
            3.8e33,
            1000.0,
            1.0e5,
            f64::INFINITY,
            1.0e-3,
            0.5,
            false,
        )
        .expect("eval_irradiated_data");
        assert_eq!(out.ln_t.to_bits(), X86_DEFAULT_NAN);
        assert_eq!(out.dln_t_dln_r.to_bits(), X86_DEFAULT_NAN);
    }

    #[test]
    fn zero_chi_rho_creates_x86_default_nan_in_partials() {
        // chiRho = dlnkap_dlnRho = 0 makes 0/0 in dlnkap_dlnT_P (#1606).
        let eos = |_: f64, _: f64| {
            Ok(AtmEosCallbackResult {
                ln_rho: -10.0,
                res: [0.0; NUM_EOS_BASIC_RESULTS],
                dres_dln_rho: [0.0; NUM_EOS_BASIC_RESULTS],
                dres_dln_t: [0.0; NUM_EOS_BASIC_RESULTS],
            })
        };
        let kap = |_: f64, _: f64, _: &AtmEosCallbackResult| {
            Ok(AtmKapCallbackResult {
                kap: 0.01,
                dlnkap_dln_rho: 0.0,
                dlnkap_dln_t: 0.0,
            })
        };
        let out = eval_irradiated(
            3.8e33, 7.0e10, 2.0e33, 6.67e-8, 1000.0, 1.0e5, 0.01, 1.0e-3, 0.5,
            eos, kap, 1.0e-6, 5, false,
        )
        .expect("eval_irradiated");
        assert_eq!(out.dln_t_dl.to_bits(), X86_DEFAULT_NAN);
        assert_eq!(out.dln_t_dln_m.to_bits(), X86_DEFAULT_NAN);
    }
}
