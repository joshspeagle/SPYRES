// SPDX-License-Identifier: GPL-3.0-or-later
//! Roche-lobe rotational distortion helpers (`w_div_w_roche_omega`,
//! `w_div_w_roche_jrot`, `eval_i_rot`, and the Fabry, Marchant & Sana 2022
//! polynomial fits `rpsi_from_re_factor`, `re_from_rpsi_factor`, `A`, `B`, `C`,
//! and `sigmoid`) matching `star/private/hydro_rotation.f90:51-226, 874-920`.

use spyres_autodiff::{
    f_max_mesa, f_min_mesa, AutoDiffReal1VarOrder1, AutoDiffReal2VarOrder1,
};
use spyres_const::{FOUR_PI, ONE_SIXTH, ONE_THIRD, TWO_THIRDS};

use crate::controls::StarError;
use crate::state::model::StarModel;
use crate::state::star_ad::{StarAdExt, StarAdOrder1, I_LNR_00, I_W_DIV_WC_00};

/// Exponent in `log(1 - w^5.626)` (`log_term_power` in `hydro_rotation.f90:51`).
pub const LOG_TERM_POWER: f64 = 5.626;

/// Upstream default for `w_div_wcrit_max2` (`star/defaults/controls.defaults:4188`).
pub const DEFAULT_W_DIV_WCRIT_MAX2: f64 = 0.90;

/// Volume-equivalent radius ratio $r_\psi / r_e$ (`rpsi_from_re_factor` in
/// `star/private/hydro_rotation.f90:874-880`; Fabry et al. 2022, Eq. A.2).
#[must_use]
#[inline]
pub fn rpsi_from_re_factor(o2: f64, o4: f64, o6: f64) -> f64 {
    1.0 - ONE_SIXTH * o2 + 0.02025 * o4 - 0.03870 * o6
}

/// Equatorial radius ratio $r_e / r_\psi$ (`re_from_rpsi_factor` in
/// `star/private/hydro_rotation.f90:882-888`; Fabry et al. 2022, Eq. A.3).
#[must_use]
#[inline]
pub fn re_from_rpsi_factor(o2: f64, o4: f64, o6: f64) -> f64 {
    1.0 + ONE_SIXTH * o2 - 0.005124 * o4 + 0.06562 * o6
}

/// Roche surface-integral factor `A` (`star/private/hydro_rotation.f90:890-896`;
/// Fabry et al. 2022, Eq. A.6).
#[must_use]
#[inline]
pub fn roche_a(o4: f64, o6: f64, o_log_term: f64) -> f64 {
    1.0 + 0.3293 * o4 - 0.4926 * o6 - 0.5560 * o_log_term
}

/// Roche moment-of-inertia factor `B` (`star/private/hydro_rotation.f90:898-905`;
/// Fabry et al. 2022, Eq. A.7).
#[must_use]
#[inline]
pub fn roche_b(o2: f64, o4: f64, o6: f64, o_log_term: f64) -> f64 {
    1.0 + o2 / 5.0 + 0.4140 * o4 - 0.8650 * o6 - 0.8370 * o_log_term
}

/// Roche specific-angular-momentum factor `C`
/// (`star/private/hydro_rotation.f90:907-914`; Fabry et al. 2022, Eq. A.12).
#[must_use]
#[inline]
pub fn roche_c(o2: f64, o4: f64, o6: f64, o_log_term: f64) -> f64 {
    1.0 + (17.0 / 60.0) * o2 + 0.4010 * o4 - 0.8606 * o6 - 0.9305 * o_log_term
}

/// Smoothly maps $|x| \in [x_{\max 1}, \infty)$ onto $[x_{\max 1}, x_{\max 2})$
/// (`sigmoid` in `star/private/hydro_rotation.f90:916-920`).
#[must_use]
#[inline]
pub fn roche_sigmoid(x: f64, xmax1: f64, xmax2: f64) -> f64 {
    2.0 * (xmax2 - xmax1)
        / (1.0 + spyres_math::exp(-2.0 * (x.abs() - xmax1) / (xmax2 - xmax1)))
        - xmax2
        + 2.0 * xmax1
}

/// Computes `w_div_w_roche` for a known angular frequency `omega`
/// ($\mathrm{rad\,s^{-1}}$), volume-equivalent radius `rpsi` ($\mathrm{cm}$),
/// and enclosed mass `m_phi` ($\mathrm{g}$) matching `w_div_w_roche_omega` in
/// `star/private/hydro_rotation.f90:55-108`.
#[must_use]
pub fn w_div_w_roche_omega(
    rpsi: f64,
    m_phi: f64,
    omega: f64,
    cgrav: f64,
    max_w: f64,
    max_w2: f64,
    w_div_wc_flag: bool,
) -> f64 {
    if omega == 0.0 {
        return 0.0;
    }

    let mut dimless_rpsi = rpsi * spyres_math::pow(omega.abs(), TWO_THIRDS)
        / spyres_math::pow(cgrav * m_phi, ONE_THIRD);

    let mut wr;
    if w_div_wc_flag {
        wr = max_w;
        let rpsi_lim1 = spyres_math::pow(wr, TWO_THIRDS)
            * rpsi_from_re_factor(
                spyres_math::pow2(wr),
                spyres_math::pow4(wr),
                spyres_math::pow6(wr),
            );

        wr = max_w2;
        let rpsi_lim2 = spyres_math::pow(wr, TWO_THIRDS)
            * rpsi_from_re_factor(
                spyres_math::pow2(wr),
                spyres_math::pow4(wr),
                spyres_math::pow6(wr),
            );

        if dimless_rpsi.abs() > rpsi_lim1 {
            dimless_rpsi =
                roche_sigmoid(dimless_rpsi.abs(), rpsi_lim1, rpsi_lim2);
        }
    } else {
        wr = max_w;
        let new_dimless_rpsi = spyres_math::pow(wr, TWO_THIRDS)
            * rpsi_from_re_factor(
                spyres_math::pow2(wr),
                spyres_math::pow4(wr),
                spyres_math::pow6(wr),
            );
        if dimless_rpsi > new_dimless_rpsi {
            return wr;
        }
    }

    let mut wr_high = wr;
    let mut wr_low = 0.0_f64;
    while wr_high - wr_low > 1.0e-6 {
        wr = 0.5 * (wr_high + wr_low);
        let new_dimless_rpsi = spyres_math::pow(wr, TWO_THIRDS)
            * rpsi_from_re_factor(
                spyres_math::pow2(wr),
                spyres_math::pow4(wr),
                spyres_math::pow6(wr),
            );
        if dimless_rpsi > new_dimless_rpsi {
            wr_low = wr;
        } else {
            wr_high = wr;
        }
    }
    let mut w_roche = 0.5 * (wr_high + wr_low);
    if omega < 0.0 {
        w_roche = -w_roche;
    }
    w_roche
}

/// Computes `w_div_w_roche` for a known specific angular momentum `jrot`
/// ($\mathrm{cm^2\,s^{-1}}$), volume-equivalent radius `rpsi` ($\mathrm{cm}$),
/// and enclosed mass `m_phi` ($\mathrm{g}$) matching `w_div_w_roche_jrot` in
/// `star/private/hydro_rotation.f90:111-179`.
#[must_use]
pub fn w_div_w_roche_jrot(
    rpsi: f64,
    m_phi: f64,
    jrot: f64,
    cgrav: f64,
    max_w: f64,
    max_w2: f64,
    w_div_wc_flag: bool,
) -> f64 {
    if jrot == 0.0 {
        return 0.0;
    }

    let mut dimless_factor = jrot.abs() / (cgrav * m_phi * rpsi).sqrt();

    let mut wr;
    if w_div_wc_flag {
        wr = max_w;
        let w4 = spyres_math::pow4(wr);
        let w6 = spyres_math::pow6(wr);
        let w_log_term =
            spyres_math::log(1.0 - spyres_math::pow(wr, LOG_TERM_POWER));
        let jr_lim1 = TWO_THIRDS
            * wr
            * roche_c(spyres_math::pow2(wr), w4, w6, w_log_term)
            / roche_a(w4, w6, w_log_term);

        wr = max_w2;
        let w4 = spyres_math::pow4(wr);
        let w6 = spyres_math::pow6(wr);
        let w_log_term =
            spyres_math::log(1.0 - spyres_math::pow(wr, LOG_TERM_POWER));
        let jr_lim2 = TWO_THIRDS
            * wr
            * roche_c(spyres_math::pow2(wr), w4, w6, w_log_term)
            / roche_a(w4, w6, w_log_term);

        if dimless_factor.abs() > jr_lim1 {
            dimless_factor =
                roche_sigmoid(dimless_factor.abs(), jr_lim1, jr_lim2);
        }
    } else {
        wr = max_w;
        let w2 = spyres_math::pow2(wr);
        let w4 = spyres_math::pow4(wr);
        let w6 = spyres_math::pow6(wr);
        let w_log_term =
            spyres_math::log(1.0 - spyres_math::pow(wr, LOG_TERM_POWER));
        let new_dimless_factor =
            TWO_THIRDS * wr * roche_c(w2, w4, w6, w_log_term)
                / roche_a(w4, w6, w_log_term);
        if dimless_factor > new_dimless_factor {
            return wr;
        }
    }

    let mut wr_high = wr;
    let mut wr_low = 0.0_f64;
    while wr_high - wr_low > 1.0e-6 {
        wr = 0.5 * (wr_high + wr_low);
        let w2 = spyres_math::pow2(wr);
        let w4 = spyres_math::pow4(wr);
        let w6 = spyres_math::pow6(wr);
        let w_log_term =
            spyres_math::log(1.0 - spyres_math::pow(wr, LOG_TERM_POWER));
        let new_dimless_factor =
            TWO_THIRDS * wr * roche_c(w2, w4, w6, w_log_term)
                / roche_a(w4, w6, w_log_term);
        if dimless_factor > new_dimless_factor {
            wr_low = wr;
        } else {
            wr_high = wr;
        }
    }
    let mut w_roche = 0.5 * (wr_high + wr_low);
    if jrot < 0.0 {
        w_roche = -w_roche;
    }
    w_roche
}

/// Evaluates the shell specific moment of inertia $i_{\mathrm{rot}}$
/// ($\mathrm{cm^2}$) together with its exact first-order partial derivatives
/// $\partial i_{\mathrm{rot}} / \partial (\omega/\omega_{\mathrm{crit}})$
/// (`d1[0]`, `i_w_div_wc_00`) and $\partial i_{\mathrm{rot}} / \partial \ln r$
/// (`d1[1]`, `i_lnR_00`), mirroring `eval_i_rot` in
/// `star/private/hydro_rotation.f90:181-226` using [`AutoDiffReal2VarOrder1`]
/// so division via `powm1` matches upstream bit-for-bit.
#[must_use]
pub fn eval_i_rot_dual(
    r00: f64,
    w_div_w_crit_roche: f64,
    simple_i_rot_flag: bool,
) -> AutoDiffReal2VarOrder1 {
    if simple_i_rot_flag {
        let val = TWO_THIRDS * r00 * r00;
        AutoDiffReal2VarOrder1::new(val, [0.0, 2.0 * val])
    } else {
        // Compute i_rot following Paxton et al. 2019 (ApJS, 243, 10) in
        // upstream's exact `auto_diff_real_2var_order1` operation order
        // (`star/private/hydro_rotation.f90:204-224`).
        let w = AutoDiffReal2VarOrder1::new(w_div_w_crit_roche, [1.0, 0.0]);
        let r = AutoDiffReal2VarOrder1::new(r00, [0.0, r00]);
        let w2 = w.pow2();
        let w4 = w.pow4();
        let w6 = w.pow6();
        let lg_one_sub_w4 = (1.0 - w4).log();
        let re = r * (1.0 + w2 / 6.0 - 0.0002507 * w4 + 0.06075 * w6);
        let b = 1.0 + w2 / 5.0
            - 0.2735 * w4
            - 0.4327 * w6
            - ((3.0 / 2.0) * 0.5583) * lg_one_sub_w4;
        let a = 1.0 - 0.1076 * w4 - 0.2336 * w6 - 0.5583 * lg_one_sub_w4;
        TWO_THIRDS * re.pow2() * b / a
    }
}

/// Evaluates the shell specific moment of inertia $i_{\mathrm{rot}}$
/// ($\mathrm{cm^2}$) following Paxton et al. (2019, ApJS 243, 10), matching
/// `eval_i_rot` in `star/private/hydro_rotation.f90:181-226`.
#[must_use]
pub fn eval_i_rot(
    r00: f64,
    w_div_w_crit_roche: f64,
    simple_i_rot_flag: bool,
) -> f64 {
    eval_i_rot_dual(r00, w_div_w_crit_roche, simple_i_rot_flag).val
}

/// Evaluates single-star Roche distortion factors $(f_P, f_T)$ and their
/// derivatives with respect to $|\omega/\omega_{\mathrm{crit}}|$
/// (`d1[0]`, `i_w_div_wc_00`), matching `eval_fp_ft` in
/// `star/private/hydro_rotation.f90:775-804` using [`AutoDiffReal1VarOrder1`]
/// (Fabry, Marchant & Sana 2022, Eqs. A.10 and A.11).
#[must_use]
pub fn eval_fp_ft_single_dual(
    w_div_w_crit_roche: f64,
) -> (AutoDiffReal1VarOrder1, AutoDiffReal1VarOrder1) {
    let w = AutoDiffReal1VarOrder1::new(w_div_w_crit_roche.abs(), [1.0]);
    let w2 = w.pow2();
    let w4 = w.pow4();
    let w6 = w.pow6();
    let w_log_term = (1.0 - w.powf(LOG_TERM_POWER)).log();
    let a_omega = 1.0 + 0.3293 * w4 - 0.4926 * w6 - 0.5560 * w_log_term;
    let fp = (1.0 - TWO_THIRDS * w2 - 0.2133 * w4 - 0.1068 * w6) / a_omega;
    let ft = (1.0 - 0.07955 * w4 - 0.2322 * w6) / a_omega;
    (fp, ft)
}

/// Evaluates single-star Roche distortion factors $(f_P, f_T)$ without
/// artificial floors (`eval_fp_ft` in `star/private/hydro_rotation.f90:775-788`;
/// Fabry, Marchant & Sana 2022, Eqs. A.10 and A.11).
#[must_use]
pub fn eval_fp_ft_single(w_div_w_crit_roche: f64) -> (f64, f64) {
    let (fp, ft) = eval_fp_ft_single_dual(w_div_w_crit_roche);
    (fp.val, ft.val)
}

/// Evaluates single-star Roche distortion factors and deformed radii
/// `(fp_rot, ft_rot, r_polar, r_equatorial)` matching `eval_fp_ft` in
/// `star/private/hydro_rotation.f90:748-806` (Fabry, Marchant & Sana 2022).
#[must_use]
pub fn eval_fp_ft(r: f64, w_div_w_crit_roche: f64) -> (f64, f64, f64, f64) {
    let w = w_div_w_crit_roche.abs();
    // `w2% val`, `w4% val`, `w6% val` of `pow2(w)`, `pow4(w)`, `pow6(w)`
    // (`star/private/hydro_rotation.f90:778-780, 790`,
    // `math/private/math_pown.f90:94-121`).
    let w2 = spyres_math::pow2(w);
    let w4 = spyres_math::pow4(w);
    let w6 = spyres_math::pow6(w);
    let (fp, ft) = eval_fp_ft_single_dual(w);
    let r_eq_raw = r * re_from_rpsi_factor(w2, w4, w6);
    let r_polar = f_min_mesa(r_eq_raw / (1.0 + 0.5 * w2), r);
    let r_equatorial = f_max_mesa(r, r_eq_raw);
    (fp.val, ft.val, r_polar, r_equatorial)
}

/// Updates `s% i_rot(k)` (value in `aux.i_rot`, `lnR_00` and `w_div_wc_00`
/// partials in `aux.d_i_rot_dlnr` and `aux.d_i_rot_dw_div_wc`) at face `k`
/// for volume-equivalent radius `r` ($\mathrm{cm}$) (`set1_i_rot` in
/// `star/private/hydro_rotation.f90:317-336`): the installed
/// `other_eval_i_rot` with `use_other_eval_i_rot`, else `eval_i_rot`,
/// blended with the binary tidal value by `blend_tidal_values` (`:338-360`).
///
/// With `use_other_eval_i_rot` and no hook installed, upstream's
/// `null_other_eval_i_rot` sets `i_rot = 0` and stops; this sets zero and
/// [`require_rotation_hooks`] reports the error at the next fallible step.
pub fn set1_i_rot(model: &mut StarModel, k: usize, r: f64) {
    let w = model.aux.w_div_wc[k];
    if model.controls.use_other_eval_i_rot {
        let i_rot = match model.aux.other_eval_i_rot.clone() {
            Some(hook) => hook.0.call(model, k, r, w),
            None => StarAdOrder1::ZERO,
        };
        model.aux.i_rot[k] = i_rot.val;
        model.aux.d_i_rot_dlnr[k] = i_rot.d1[I_LNR_00];
        model.aux.d_i_rot_dw_div_wc[k] = i_rot.d1[I_W_DIV_WC_00];
        return;
    }
    let ir_single =
        eval_i_rot_dual(r, w, model.controls.mix_wind.simple_i_rot_flag);
    // `eval_i_rot` sets `i_w_div_wc_00 = 0` for `simple_i_rot_flag`
    // (`:200-201`), which [`eval_i_rot_dual`] also returns.
    let (ir_dw, ir_dlnr) = (ir_single.d1[0], ir_single.d1[1]);
    if let Some(ref hook) = model.aux.tidal_deformation {
        // `blend_tidal_values`: `final = tidal_frac*tidal +
        // (1d0 - tidal_frac)*single`, partial by partial; `roche_irot` sets
        // only the value and the `lnR_00` partial
        // (`binary/private/binary_roche_deformation.f90:292-336`).
        let td = hook.0.eval_shell(k, r, model.omega[k]);
        let f_sw = td.f_switch;
        let f_1m = 1.0 - f_sw;
        model.aux.i_rot[k] = f_sw * td.i_rot + f_1m * ir_single.val;
        model.aux.d_i_rot_dlnr[k] = f_sw * td.d_irot_dlnr + f_1m * ir_dlnr;
        model.aux.d_i_rot_dw_div_wc[k] = f_sw * 0.0 + f_1m * ir_dw;
    } else {
        model.aux.i_rot[k] = ir_single.val;
        model.aux.d_i_rot_dlnr[k] = ir_dlnr;
        model.aux.d_i_rot_dw_div_wc[k] = ir_dw;
    }
}

/// The error upstream's null `other_eval_i_rot` / `other_eval_fp_ft` raise
/// when `use_other_eval_i_rot` or `use_other_eval_fp_ft` is set without an
/// installed routine (`star/other/other_eval_i_rot.f90:39-40`,
/// `star/other/other_eval_fp_ft.f90:43-45`).
///
/// # Errors
/// [`StarError::InvalidInput`] naming the missing hook.
pub fn require_rotation_hooks(model: &StarModel) -> Result<(), StarError> {
    if !model.controls.rotation_flag {
        return Ok(());
    }
    if model.controls.use_other_eval_i_rot
        && model.aux.other_eval_i_rot.is_none()
    {
        return Err(StarError::InvalidInput(String::from(
            "use_other_eval_i_rot with no other_eval_i_rot installed: \
             null_other_eval_i_rot stops \
             (star/other/other_eval_i_rot.f90:39-40, #1921)",
        )));
    }
    if model.controls.use_other_eval_fp_ft
        && model.aux.other_eval_fp_ft.is_none()
    {
        return Err(StarError::InvalidInput(String::from(
            "use_other_eval_fp_ft with no other_eval_fp_ft installed: \
             null_other_eval_fp_ft returns ierr = -1 \
             (star/other/other_eval_fp_ft.f90:43-45, #1921)",
        )));
    }
    Ok(())
}

/// Updates `model.aux.i_rot[k]` using `r00 = exp(ln_r[k])`
/// (`update1_i_rot_from_xh` in `star/private/hydro_rotation.f90:308-315` and
/// `get_r_from_xh` in `star/private/star_utils.f90:429-440`).
pub fn update1_i_rot_from_xh(model: &mut StarModel, k: usize) {
    let r00 = spyres_math::exp(model.ln_r[k]);
    set1_i_rot(model, k, r00);
}

/// Updates `w_div_wc` (unless `skip_w_div_w_crit_roche`) from `j_rot` via
/// [`w_div_w_roche_jrot`] and recomputes `i_rot` across all faces
/// (`set_i_rot` in `star/private/hydro_rotation.f90:229-245`).
pub fn set_i_rot(model: &mut StarModel, skip_w_div_w_crit_roche: bool) {
    let nz = model.nz;
    if nz == 0 {
        return;
    }
    if model.aux.w_div_wc.len() != nz
        || model.aux.i_rot.len() != nz
        || model.aux.d_i_rot_dlnr.len() != nz
        || model.aux.d_i_rot_dw_div_wc.len() != nz
    {
        model.aux.resize(nz, model.species);
    }
    let max_w = model.controls.mix_wind.w_div_wcrit_max;
    let max_w2 = model.controls.mix_wind.w_div_wcrit_max2;
    let w_div_wc_flag = model.controls.w_div_wc_flag;
    for k in 0..nz {
        if !skip_w_div_w_crit_roche {
            model.aux.w_div_wc[k] = w_div_w_roche_jrot(
                model.r[k],
                model.m[k],
                model.j_rot[k],
                model.cgrav[k],
                max_w,
                max_w2,
                w_div_wc_flag,
            );
        }
        let r_k = model.r[k];
        set1_i_rot(model, k, r_k);
    }
}

/// Computes `i_rot` from `j_rot / omega` when `omega != 0`, falling back to
/// [`update1_i_rot_from_xh`] at non-rotating faces
/// (`set_i_rot_from_omega_and_j_rot` in
/// `star/private/hydro_rotation.f90:247-264`).
pub fn set_i_rot_from_omega_and_j_rot(model: &mut StarModel) {
    let nz = model.nz;
    if nz == 0 {
        return;
    }
    if model.aux.i_rot.len() != nz
        || model.aux.d_i_rot_dlnr.len() != nz
        || model.aux.d_i_rot_dw_div_wc.len() != nz
        || model.aux.w_div_wc.len() != nz
    {
        model.aux.resize(nz, model.species);
    }
    for k in 0..nz {
        if model.omega[k] == 0.0 {
            update1_i_rot_from_xh(model, k);
        } else {
            // `s% i_rot(k) = 0d0` clears every partial before the value
            // is set (`:255-256`).
            model.aux.i_rot[k] = model.j_rot[k] / model.omega[k];
            model.aux.d_i_rot_dlnr[k] = 0.0;
            model.aux.d_i_rot_dw_div_wc[k] = 0.0;
        }
    }
}

/// Sets specific angular momentum `j_rot[k] = i_rot[k] * omega[k]` across all
/// faces (`set_j_rot` in `star/private/hydro_rotation.f90:266-275`).
pub fn set_j_rot(model: &mut StarModel) {
    for k in 0..model.nz {
        model.j_rot[k] = model.aux.i_rot[k] * model.omega[k];
    }
}

/// Sets face angular velocity `omega[k] = j_rot[k] / i_rot[k]` across all
/// faces (`set_omega` in `star/private/hydro_rotation.f90:277-287`).
pub fn set_omega(model: &mut StarModel) {
    for k in 0..model.nz {
        model.omega[k] = model.j_rot[k] / model.aux.i_rot[k];
    }
}

/// Updates `w_div_wc` from `j_rot` (zero where `j_rot == 0`) and `i_rot`
/// from `ln_r` (`use_xh_to_update_i_rot` in
/// `star/private/hydro_rotation.f90:362-380`).
pub fn use_xh_to_update_i_rot(model: &mut StarModel) {
    let nz = model.nz;
    if nz == 0 {
        return;
    }
    if model.aux.w_div_wc.len() != nz || model.aux.i_rot.len() != nz {
        model.aux.resize(nz, model.species);
    }
    let max_w = model.controls.mix_wind.w_div_wcrit_max;
    let max_w2 = model.controls.mix_wind.w_div_wcrit_max2;
    let w_div_wc_flag = model.controls.w_div_wc_flag;
    for k in 0..nz {
        if model.j_rot[k] == 0.0 {
            model.aux.w_div_wc[k] = 0.0;
        } else {
            let r00 = spyres_math::exp(model.ln_r[k]);
            model.aux.w_div_wc[k] = w_div_w_roche_jrot(
                r00,
                model.m[k],
                model.j_rot[k],
                model.cgrav[k],
                max_w,
                max_w2,
                w_div_wc_flag,
            );
        }
        update1_i_rot_from_xh(model, k);
    }
}

/// Updates `w_div_wc`, `i_rot`, and `j_rot = i_rot * omega` from `ln_r` and
/// `omega` (`use_xh_to_update_i_rot_and_j_rot` in
/// `star/private/hydro_rotation.f90:382-397`).
pub fn use_xh_to_update_i_rot_and_j_rot(model: &mut StarModel) {
    let nz = model.nz;
    if nz == 0 {
        return;
    }
    if model.aux.w_div_wc.len() != nz || model.aux.i_rot.len() != nz {
        model.aux.resize(nz, model.species);
    }
    let max_w = model.controls.mix_wind.w_div_wcrit_max;
    let max_w2 = model.controls.mix_wind.w_div_wcrit_max2;
    let w_div_wc_flag = model.controls.w_div_wc_flag;
    for k in 0..nz {
        let r00 = spyres_math::exp(model.ln_r[k]);
        model.aux.w_div_wc[k] = w_div_w_roche_omega(
            r00,
            model.m[k],
            model.omega[k],
            model.cgrav[k],
            max_w,
            max_w2,
            w_div_wc_flag,
        );
        update1_i_rot_from_xh(model, k);
    }
    set_j_rot(model);
}

/// `(r_polar(k), r_equatorial(k))` in cm as `set_rotation_info` would store
/// them now (`star/private/hydro_rotation.f90:550-574`): the
/// `other_eval_fp_ft` values with `use_other_eval_fp_ft` (the stored ones
/// when it fails or none is installed), `r` with the binary tidal hook, else
/// those of `eval_fp_ft`.
#[must_use]
pub fn face_radii_as_set_rotation_info(
    model: &StarModel,
    k: usize,
) -> (f64, f64) {
    let r = model.r[k];
    if model.controls.use_other_eval_fp_ft {
        let stored = (model.aux.r_polar[k], model.aux.r_equatorial[k]);
        return model.aux.other_eval_fp_ft.as_ref().map_or(stored, |hook| {
            hook.0
                .call(
                    model,
                    k,
                    model.m[k],
                    r,
                    model.rho[k],
                    model.omega[k],
                    stored.0,
                    stored.1,
                )
                .map_or(stored, |out| (out.r_polar, out.r_equatorial))
        });
    }
    if model.aux.tidal_deformation.is_some() {
        return (r, r);
    }
    let w = model.aux.w_div_wc.get(k).copied().unwrap_or(0.0);
    let (_, _, r_polar, r_equatorial) = eval_fp_ft(r, w);
    (r_polar, r_equatorial)
}

/// One face of the `set_rotation_info` loop
/// (`star/private/hydro_rotation.f90:550-582`): `other_eval_fp_ft` with
/// `use_other_eval_fp_ft`, else `eval_fp_ft` (also setting `r_polar` and
/// `r_equatorial`) blended with `binary_other_fp_ft`, whose `roche_fp_ft`
/// sets both radii to `r` (`binary/private/binary_roche_deformation.f90:288-289`).
pub(crate) fn apply_face_fp_ft(
    model: &mut StarModel,
    k: usize,
    r_k: f64,
    om_k: f64,
    tidal: Option<&crate::state::aux_hooks::TidalDeformationHandle>,
) {
    if model.controls.use_other_eval_fp_ft {
        // `ierr` is OpenMP-private in the loop (`:550`), so a failure leaves
        // the stored values and is not returned; with no hook installed,
        // `null_other_eval_fp_ft` likewise writes nothing.
        if let Some(hook) = model.aux.other_eval_fp_ft.clone() {
            if let Ok(out) = hook.0.call(
                model,
                k,
                model.m[k],
                r_k,
                model.rho[k],
                om_k,
                model.aux.r_polar[k],
                model.aux.r_equatorial[k],
            ) {
                model.aux.fp_rot[k] = out.fp.val;
                model.aux.d_fp_rot_dlnr[k] = out.fp.d1[I_LNR_00];
                model.aux.d_fp_rot_dw_div_wc[k] = out.fp.d1[I_W_DIV_WC_00];
                model.aux.ft_rot[k] = out.ft.val;
                model.aux.d_ft_rot_dlnr[k] = out.ft.d1[I_LNR_00];
                model.aux.d_ft_rot_dw_div_wc[k] = out.ft.d1[I_W_DIV_WC_00];
                model.aux.r_polar[k] = out.r_polar;
                model.aux.r_equatorial[k] = out.r_equatorial;
            }
        }
        return;
    }
    let (_, _, r_polar, r_equatorial) = eval_fp_ft(r_k, model.aux.w_div_wc[k]);
    if tidal.is_some() {
        model.aux.r_polar[k] = r_k;
        model.aux.r_equatorial[k] = r_k;
    } else {
        model.aux.r_polar[k] = r_polar;
        model.aux.r_equatorial[k] = r_equatorial;
    }
    let (fp_dual, ft_dual) = eval_fp_ft_single_dual(model.aux.w_div_wc[k]);
    let (fp_s, ft_s) = (fp_dual.val, ft_dual.val);
    // `eval_fp_ft` stores `r_polar(k)` and `r_equatorial(k)` from `s% r(k)`
    // and `w_div_w_crit_roche(k)` (`star/private/hydro_rotation.f90:560-562,
    // 790-795`); a tidal hook then overwrites both with `r`
    // (`hydro_rotation.f90:568-571`,
    // `binary/private/binary_roche_deformation.f90:288-289`).
    let (_, _, r_polar, r_equatorial) = eval_fp_ft(r_k, model.aux.w_div_wc[k]);
    if tidal.is_some() {
        model.aux.r_polar[k] = r_k;
        model.aux.r_equatorial[k] = r_k;
    } else {
        model.aux.r_polar[k] = r_polar;
        model.aux.r_equatorial[k] = r_equatorial;
    }
    // `fp% d1Array(i_w_div_wc_00) = fp_temp% d1val1` only when
    // `w_div_wc_flag` (`star/private/hydro_rotation.f90:799-804`).
    let (dfp_s, dft_s) = if model.controls.w_div_wc_flag {
        (fp_dual.d1[0], ft_dual.d1[0])
    } else {
        (0.0, 0.0)
    };
    if let Some(hook) = tidal {
        let td = hook.0.eval_shell(k, r_k, om_k);
        let f_sw = td.f_switch;
        let f_1m = 1.0 - f_sw;
        model.aux.fp_rot[k] = f_sw * td.fp + f_1m * fp_s;
        model.aux.d_fp_rot_dlnr[k] = f_sw * td.d_fp_dlnr;
        model.aux.ft_rot[k] = f_sw * td.ft + f_1m * ft_s;
        model.aux.d_ft_rot_dlnr[k] = f_sw * td.d_ft_dlnr;
        // `final = tidal_frac*tidal + (1d0 - tidal_frac)*single`
        // (`star/private/hydro_rotation.f90:359`).
        model.aux.d_fp_rot_dw_div_wc[k] = f_1m * dfp_s;
        model.aux.d_ft_rot_dw_div_wc[k] = f_1m * dft_s;
    } else {
        model.aux.fp_rot[k] = fp_s;
        model.aux.d_fp_rot_dlnr[k] = 0.0;
        model.aux.ft_rot[k] = ft_s;
        model.aux.d_ft_rot_dlnr[k] = 0.0;
        model.aux.d_fp_rot_dw_div_wc[k] = dfp_s;
        model.aux.d_ft_rot_dw_div_wc[k] = dft_s;
    }
}

/// `s% fp_rot(k)` as the `auto_diff_real_star_order1` that upstream stores
/// (`star_data/public/star_data_step_work.inc:153`), in cell `k`'s stencil:
/// the value, the `lnR_00` partial that `set_rotation_info` gives it from the
/// tidal blend (`star/private/hydro_rotation.f90:338-360, 568-573`,
/// `binary/private/binary_roche_deformation.f90:284`), and the
/// `i_w_div_wc_00` partial that `eval_fp_ft` sets with `w_div_wc_flag`
/// (`hydro_rotation.f90:799-804`). Both are zero for a single star without
/// `w_div_wc_flag`. Faces without stored values read `1` with no partials.
#[must_use]
pub(crate) fn wrap_fp_rot_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    let mut out =
        StarAdOrder1::constant(model.aux.fp_rot.get(k).copied().unwrap_or(1.0));
    out.d1[I_W_DIV_WC_00] =
        model.aux.d_fp_rot_dw_div_wc.get(k).copied().unwrap_or(0.0);
    out.d1[I_LNR_00] = model.aux.d_fp_rot_dlnr.get(k).copied().unwrap_or(0.0);
    out
}

/// `s% ft_rot(k)` with its `lnR_00` and `i_w_div_wc_00` partials, as
/// [`wrap_fp_rot_00`] (`binary/private/binary_roche_deformation.f90:285`).
#[must_use]
pub(crate) fn wrap_ft_rot_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    let mut out =
        StarAdOrder1::constant(model.aux.ft_rot.get(k).copied().unwrap_or(1.0));
    out.d1[I_W_DIV_WC_00] =
        model.aux.d_ft_rot_dw_div_wc.get(k).copied().unwrap_or(0.0);
    out.d1[I_LNR_00] = model.aux.d_ft_rot_dlnr.get(k).copied().unwrap_or(0.0);
    out
}

/// `jr = (2/3) w C(w) / A(w)`, the dimensionless specific angular momentum
/// $j/\sqrt{G m r_\psi}$ at $w = \omega/\omega_{\mathrm{crit}}$ (`jr_lim1`,
/// `jr_lim2` in `do1_w_div_wc_eqn`, `star/private/hydro_eqns.f90:614-624`).
fn dimless_jrot_of_w(wwc: f64) -> f64 {
    let wwc4 = spyres_math::pow4(wwc);
    let wwc6 = spyres_math::pow6(wwc);
    let wwc_log_term =
        spyres_math::log(1.0 - spyres_math::pow(wwc, LOG_TERM_POWER));
    TWO_THIRDS * wwc * roche_c(spyres_math::pow2(wwc), wwc4, wwc6, wwc_log_term)
        / roche_a(wwc4, wwc6, wwc_log_term)
}

/// Residual of the algebraic `w_div_wc` equation at face `k`
/// (`do1_w_div_wc_eqn`, `star/private/hydro_eqns.f90:592-664`):
/// $j/\sqrt{G m r} - \tfrac{2}{3} w\,C(w)/A(w)$, with the dimensionless
/// angular momentum passed through the smooth cap between `jr_lim1` and
/// `jr_lim2` when it exceeds `jr_lim1`. With `j_rot_flag`, `j_rot` is the
/// solver variable `wrap_jrot_00`; otherwise it enters as a constant
/// (`hydro_eqns.f90:633-639`).
#[must_use]
pub fn w_div_wc_residual(model: &StarModel, k: usize) -> StarAdOrder1 {
    let jr_lim1 = dimless_jrot_of_w(model.controls.mix_wind.w_div_wcrit_max);
    let jr_lim2 = dimless_jrot_of_w(model.controls.mix_wind.w_div_wcrit_max2);

    // `w_d_wc00 = wrap_w_div_wc_00(s, k)` (`star/private/auto_diff_support.f90:1313-1320`).
    let w = StarAdOrder1::variable(model.aux.w_div_wc[k], I_W_DIV_WC_00);
    let w4 = w.pow4();
    let w6 = w.pow6();
    let w_log_term = (1.0 - w.powf(LOG_TERM_POWER)).log();
    let a_ad = 1.0 + 0.3293 * w4 - 0.4926 * w6 - 0.5560 * w_log_term;
    let c_ad = 1.0 + 17.0 / 60.0 * w.pow2() + 0.4010 * w4
        - 0.8606 * w6
        - 0.9305 * w_log_term;

    let r00 = crate::hydro::momentum::wrap_r_00(model, k);
    let jrot_ratio = if model.controls.j_rot_flag {
        let jrot00 = StarAdOrder1::variable(
            model.j_rot[k],
            crate::state::star_ad::I_JROT_00,
        );
        jrot00 / (model.cgrav[k] * model.m[k] * r00).sqrt()
    } else {
        model.j_rot[k] / (model.cgrav[k] * model.m[k] * r00).sqrt()
    };
    let rhs = TWO_THIRDS * w * c_ad / a_ad;
    if jrot_ratio.val.abs() > jr_lim1 {
        let mut sigmoid_jrot_ratio = 2.0 * (jr_lim2 - jr_lim1)
            / (1.0
                + (-2.0 * (jrot_ratio.abs() - jr_lim1) / (jr_lim2 - jr_lim1))
                    .exp())
            - jr_lim2
            + 2.0 * jr_lim1;
        if jrot_ratio.val < 0.0 {
            sigmoid_jrot_ratio = -sigmoid_jrot_ratio;
        }
        sigmoid_jrot_ratio - rhs
    } else {
        jrot_ratio - rhs
    }
}

/// Stores the `w_div_wc` residual and its partials in `sys`
/// (`do1_w_div_wc_eqn` with `save_eqn_residual_info`,
/// `star/private/hydro_eqns.f90:592-664`).
pub fn do1_w_div_wc_eqn(
    model: &StarModel,
    k: usize,
    sys: &mut crate::hydro::eqns::HenyeySystem,
) {
    let Some(i_equ) = model.layout.i_equ_w_div_wc else {
        return;
    };
    if i_equ >= sys.nvar {
        return;
    }
    let resid = w_div_wc_residual(model, k);
    sys.save_eqn_residual(&model.layout, k, i_equ, &resid);
}

/// Updates `i_rot`, `omega` (from `j_rot`), Roche distortion factors
/// `fp_rot` and `ft_rot`, and `r_polar`/`r_equatorial` across all faces (`set_rotation_info` in
/// `star/private/hydro_rotation.f90:537-586`).
pub fn set_rotation_info(model: &mut StarModel, skip_w_div_w_crit_roche: bool) {
    let nz = model.nz;
    if !model.controls.rotation_flag || nz == 0 {
        return;
    }
    if model.aux.fp_rot.len() != nz
        || model.aux.d_fp_rot_dlnr.len() != nz
        || model.aux.ft_rot.len() != nz
        || model.aux.d_ft_rot_dlnr.len() != nz
        || model.aux.d_fp_rot_dw_div_wc.len() != nz
        || model.aux.d_ft_rot_dw_div_wc.len() != nz
        || model.aux.r_polar.len() != nz
        || model.aux.r_equatorial.len() != nz
    {
        model.aux.resize(nz, model.species);
    }
    set_i_rot(model, skip_w_div_w_crit_roche);
    set_omega(model);
    let tidal = model.aux.tidal_deformation.clone();
    for k in 0..nz {
        apply_face_fp_ft(model, k, model.r[k], model.omega[k], tidal.as_ref());
    }
}

/// Computes cell-centered angular momentum diffusion coefficients `am_sig`
/// ($\mathrm{g\,s^{-1}}$) from face viscosities `am_nu` ($\mathrm{cm^2\,s^{-1}}$)
/// over 0-based range `nzlo..nzhi`, applying upstream's `am_sig_term_limit`
/// stiffness bound without artificial caps (`get1_am_sig` in
/// `star/private/hydro_rotation.f90:437-490`).
pub fn get1_am_sig(
    model: &StarModel,
    nzlo: usize,
    nzhi: usize,
    am_nu: &[f64],
    am_sig: &mut [f64],
    dt: f64,
) {
    let nz = model.nz;
    if nz == 0 || nzlo >= nzhi || nzhi > nz {
        return;
    }
    let xmstar = model.xmstar;
    let sig_term_limit = model.controls.mix_wind.am_sig_term_limit;

    let mut nz2 = nzhi;
    if nzhi == nz {
        let k = nz - 1;
        let d_val = 0.0_f64;
        let r = 0.5 * model.r[k];
        let s1 = FOUR_PI * r * r * model.rho[k];
        am_sig[k] = s1 * s1 * d_val / model.dm[k];
        nz2 = nz - 1;
    }
    for k in nzlo..nz2 {
        let am_nu_e00 = f_max_mesa(am_nu[k], 0.0);
        let am_nu_ep1 = f_max_mesa(0.0, am_nu[k + 1]);
        // Meynet, Maeder, & Mowlavi, A&A 416, 1023-1036, 2004, eqn 51 with f = 1/2.
        let d_val = 2.0 * (am_nu_e00 * am_nu_ep1)
            / f_max_mesa(am_nu_e00 + am_nu_ep1, 1.0e-99);
        let r = 0.5 * (model.r[k] + model.r[k + 1]);
        let s1 = FOUR_PI * r * r * model.rho[k];
        am_sig[k] = s1 * s1 * d_val / model.dm[k];
    }

    for k in nzlo..nzhi {
        let dmbar = if k + 1 < nz {
            xmstar * f_min_mesa(model.dq[k], model.dq[k + 1])
        } else {
            xmstar * model.dq[k]
        };
        let siglim = sig_term_limit * dmbar / dt;
        if am_sig[k] > siglim {
            am_sig[k] = siglim;
        }
    }
}

/// Computes `model.aux.am_sig_j` and `model.aux.am_sig_omega` over 0-based
/// range `nzlo..nzhi`, limiting the sum `am_nu_j + am_nu_omega` before
/// splitting (`get_rotation_sigmas` in `star/private/hydro_rotation.f90:399-435`).
pub fn get_rotation_sigmas(
    model: &mut StarModel,
    nzlo: usize,
    nzhi: usize,
    dt: f64,
) {
    let nz = model.nz;
    if nz == 0 || nzlo >= nzhi || nzhi > nz {
        return;
    }
    if model.aux.am_nu_j.len() != nz
        || model.aux.am_nu_omega.len() != nz
        || model.aux.am_sig_j.len() != nz
        || model.aux.am_sig_omega.len() != nz
    {
        model.aux.resize(nz, model.species);
    }

    let am_nu_j = model.aux.am_nu_j.clone();
    let mut am_sig_j = model.aux.am_sig_j.clone();
    get1_am_sig(model, nzlo, nzhi, &am_nu_j, &mut am_sig_j, dt);

    let am_nu: Vec<f64> = (0..nz)
        .map(|k| model.aux.am_nu_j[k] + model.aux.am_nu_omega[k])
        .collect();
    let mut am_sig = vec![0.0_f64; nz];
    get1_am_sig(model, nzlo, nzhi, &am_nu, &mut am_sig, dt);

    for k in 0..nz {
        model.aux.am_sig_j[k] = am_sig_j[k];
        model.aux.am_sig_omega[k] = f_max_mesa(am_sig[k] - am_sig_j[k], 0.0);
    }
}

/// Returns total stellar angular momentum $\sum_{k=0}^{\mathrm{nz}-1} \overline{\Delta m}_k j_{\mathrm{rot},k}$
/// in $\mathrm{g\,cm^2\,s^{-1}}$ (`total_angular_momentum` in
/// `star/private/star_utils.f90:1838-1846`).
#[must_use]
pub fn total_angular_momentum(model: &StarModel) -> f64 {
    if !model.controls.rotation_flag {
        return 0.0;
    }
    let mut j_tot = 0.0_f64;
    for k in 0..model.nz {
        j_tot += model.dm_bar[k] * model.j_rot[k];
    }
    j_tot
}
