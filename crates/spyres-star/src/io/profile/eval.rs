// SPDX-License-Identifier: GPL-3.0-or-later
//! Radial `profileN.data` scalar evaluation (`star/private/profile_getval.f90`).

use spyres_autodiff::f_max_mesa;
use spyres_chem::NuclideCatalog;
use spyres_const::{
    MixingType, AMU, AVO, BOLTZ_SIGMA, CLIGHT, FOUR_PI, FOUR_THIRDS_PI, KERG,
    LN10, L_SUN, M_SUN, QE, R_SUN, SECDAY, SECYER, SQRT_2_DIV_3, TWO_PI,
};
use spyres_eos::{
    I_DE_DRHO, I_FRAC_CMS, I_FRAC_FREE_EOS, I_FRAC_HELM, I_FRAC_IDEAL,
    I_FRAC_OPAL_SCVH, I_FRAC_PC, I_FRAC_SKYE, I_LN_PGAS, I_PHASE,
};
use spyres_math::safe_log;
use spyres_net::types::NetGeneralInfo;

use super::columns::ProfileColumnSpec;
use crate::controls::StarError;
use crate::hydro::cell_energy::{cell_specific_ke, cell_specific_pe};
use crate::io::history::MesaCellValue;
use crate::io::profile_getval_extra::{
    am_nu_factor_at, cooling_time_scale, eps_nuc_time_scale,
    get_brunt_n_div_r_integral, get_dlog_eps_dlogp, get_dlogx_dlogp, get_etrb,
    get_k_r_integral, get_l_vel, get_ladv, get_lconv, get_lrad,
    get_rho_face_val, get_w, if_rot, qhse_time_scale, tau_eff,
};
use crate::io::report::{
    csound_face_at, equatorial_and_polar_r_cm, eval_astero_report_scalars,
    eval_upstream_omega_crit, get_ledd, resolve_iso_slot, safe_log10,
    StepReportContext,
};
use crate::pulse::gyre_data::interp_val_to_pt_slices;
use crate::pulse::gyre_data::GyreDataError;
use crate::state::model::StarModel;

/// Caller-supplied inputs for profile columns that upstream takes from
/// `star_info` but SPYRES does not keep on [`StarModel`]: the net, and the
/// `profile_extra` columns a `run_star_extras` fills.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProfileEvalExtras<'a> {
    /// Extra numbered `profile_extra(k, 1..=100)` column slices (`len = nz` each).
    pub profile_extra: &'a [&'a [f64]],
    /// Optional column names for `profile_extra(1..=100)` (`profile_extra_name`).
    pub profile_extra_names: &'a [&'a str],
    /// Active nuclear reaction network metadata (`net_handle` -> `NetGeneralInfo`).
    pub net: Option<&'a NetGeneralInfo>,
}

/// Signed base-10 logarithm `sign(1d0, val) * log10(max(1d0, abs(val)))`
/// (`star/private/profile_getval.f90:468, 476, 480, 483`).
#[inline]
fn signed_log(val: f64) -> f64 {
    let sgn = if val.is_sign_negative() { -1.0 } else { 1.0 };
    sgn * spyres_math::log10(f_max_mesa(1.0, val.abs()))
}

/// Error for a profile column whose per-zone array SPYRES has not filled at
/// zone `k` (zero-based). Upstream reads `s% <array>(k)`, which `alloc.f90`
/// sizes to `nz`; a shorter SPYRES array means the quantity was never set,
/// so there is no value to write (`#169`, `#1616`).
fn unset_zone(column: &str, array: &str, k: usize) -> StarError {
    StarError::InvalidInput(format!(
        "profile column `{column}`: zone {} of `{array}` was never set in \
         SPYRES; upstream reads s% {array}(k) \
         (star/private/profile_getval.f90, #169, #1616)",
        k + 1
    ))
}

/// Error for a profile column whose scalar input SPYRES has not set.
fn not_set(column: &str, field: &str) -> StarError {
    StarError::InvalidInput(format!(
        "profile column `{column}`: `{field}` is not set \
         (star/private/profile_getval.f90, #169, #1616)"
    ))
}

/// Error for a face interpolation `interp_val_to_pt` could not evaluate.
fn face_interp_failed(column: &str, e: &GyreDataError) -> StarError {
    StarError::InvalidInput(format!(
        "profile column `{column}`: interp_val_to_pt failed ({e}) \
         (star/private/profile_getval.f90, #169)"
    ))
}

/// Reads stored `s% v_div_csound(k)` (`star/private/report.f90:316`,
/// `profile_getval.f90:981-984`), failing loudly with
/// [`StarError::InvalidInput`] if unset (`Vec::new()`, shorter than `nz`, or
/// `NaN` from `fill_arrays_with_NaNs` at `alloc.f90:753, 1756`).
pub(crate) fn read_stored_v_div_csound(
    model: &StarModel,
    k: usize,
) -> Result<f64, StarError> {
    let vdc = &model.aux.v_div_csound;
    if vdc.len() < model.nz {
        return Err(StarError::InvalidInput(format!(
            "v_div_csound unset (len {} for nz = {}; \
             star/private/report.f90:316, profile_getval.f90:981-984)",
            vdc.len(),
            model.nz
        )));
    }
    let val = vdc.get(k).copied().ok_or_else(|| {
        StarError::InvalidInput(format!(
            "v_div_csound[{k}] unset (len {} for nz = {}; \
             star/private/report.f90:316, profile_getval.f90:981-984)",
            vdc.len(),
            model.nz
        ))
    })?;
    if val.is_nan() {
        return Err(StarError::InvalidInput(format!(
            "v_div_csound[{k}] is unset NaN \
             (star/private/alloc.f90:753, report.f90:316, \
             profile_getval.f90:981-984)"
        )));
    }
    Ok(val)
}

/// `s% extra_opacity_factor(k)`, which `set_micro_vars` fills with
/// `s% opacity_factor` for every cell unless `use_other_opacity_factor`
/// (`star/private/micro.f90:152-157`). SPYRES has no `other_opacity_factor`
/// hook in a run: `use_other_opacity_factor` is not a [`StarControls`]
/// field, so an inlist that sets it stops as an unsupported control
/// (`#147`). The temperature ramp of `do_kap_for_cell` (`micro.f90:622-637`)
/// acts on a local copy and is not stored.
///
/// [`StarControls`]: crate::controls::StarControls
fn extra_opacity_factor(model: &StarModel) -> f64 {
    model.controls.opacity_factor
}

/// `s% chiRho_for_partials(k)`, set from the same EOS call as `Pgas`, `Peos`
/// and `d_dlnd` (`star/private/micro.f90:497`).
fn chi_rho_for_partials(model: &StarModel, k: usize) -> f64 {
    model.pgas[k] * model.eos_d_dlnd[k][I_LN_PGAS] / model.peos[k]
}

/// `s% chiT_for_partials(k)` (`star/private/micro.f90:498`).
fn chi_t_for_partials(model: &StarModel, k: usize) -> f64 {
    (model.pgas[k] * model.eos_d_dlnt[k][I_LN_PGAS] + 4.0 * model.prad[k])
        / model.peos[k]
}

/// `eval_cell_section_total_energy(s,k,k)` (`star/private/star_utils.f90:2563-2579`)
/// for a zero-based cell `k < nz`, which is always a valid one-cell range.
fn cell_section_total_energy(model: &StarModel, k: usize) -> f64 {
    crate::state::star_utils_ext::eval_cell_section_total_energy(model, k, k)
        .unwrap_or_else(|e| unreachable!("cell {k} < nz: {e:?}"))
}

pub(crate) struct ProfilePrefixCache {
    dm_prefix: Vec<f64>,
    dq_prefix: Vec<f64>,
    ergs_error_prefix: Vec<f64>,
    thermal_time_num_prefix: Vec<f64>,
    j_rot_dm_suffix: Vec<f64>,
    extra_heat_dm_suffix: Vec<f64>,
    acoustic_depth: Vec<f64>,
    acoustic_radius: Vec<f64>,
    photosphere_acoustic_r: f64,
    nu_max: f64,
    cno_slots: [Option<usize>; 3],
    h_he_slots: [Option<usize>; 2],
}

impl ProfilePrefixCache {
    #[allow(clippy::too_many_lines)]
    pub(crate) fn build(
        model: &StarModel,
        ctx: &StepReportContext,
        specs: &[ProfileColumnSpec],
    ) -> Result<Self, StarError> {
        let nz = model.nz;
        let unset_at =
            |array: &str, k: usize| unset_zone("(prefix sum)", array, k);
        let mut need_dm = false;
        let mut need_dq = false;
        let mut need_ergs_int = false;
        let mut need_therm_surf = false;
        let mut need_j_rot_in = false;
        let mut need_extra_l = false;
        let mut need_ac = false;
        let mut need_phot_ac_r = false;
        let mut need_nu_max = false;
        for sp in specs {
            if let ProfileColumnSpec::Scalar(n) = sp {
                match *n {
                    "xm" | "logxm" => need_dm = true,
                    "xq" | "logxq" | "log_column_depth" => need_dq = true,
                    "ergs_error_integral" | "ergs_rel_error_integral" => {
                        need_ergs_int = true;
                    }
                    "thermal_time_to_surface"
                    | "log_thermal_time_to_surface" => {
                        need_therm_surf = true;
                    }
                    "log_J_inside" | "log_J_div_M53" => {
                        need_j_rot_in = true;
                    }
                    "extra_L" | "log_extra_L" => need_extra_l = true,
                    "brunt_N2_sub_omega2"
                    | "sl2_sub_omega2"
                    | "k_r_integral" => {
                        need_nu_max = true;
                    }
                    "acoustic_depth"
                    | "log_acoustic_depth"
                    | "acoustic_radius"
                    | "log_acoustic_radius" => need_ac = true,
                    "acoustic_r_div_R_phot" => {
                        need_ac = true;
                        need_phot_ac_r = true;
                    }
                    _ => {}
                }
            }
        }
        let dm_prefix = if need_dm {
            let mut v = Vec::with_capacity(nz);
            let mut acc = 0.0;
            for k in 0..nz {
                v.push(acc);
                acc += model.dm[k];
            }
            v
        } else {
            Vec::new()
        };
        let dq_prefix = if need_dq {
            let mut v = Vec::with_capacity(nz);
            let mut acc = 0.0;
            for k in 0..nz {
                v.push(acc);
                acc += model.dq[k];
            }
            v
        } else {
            Vec::new()
        };
        let ergs_error_prefix = if need_ergs_int {
            let mut v = Vec::with_capacity(nz);
            let mut acc = 0.0;
            for k in 0..nz {
                acc += model
                    .aux
                    .ergs_error
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("ergs_error", k))?;
                v.push(acc);
            }
            v
        } else {
            Vec::new()
        };
        let thermal_time_num_prefix = if need_therm_surf {
            let mut v = Vec::with_capacity(nz);
            let mut acc = 0.0;
            for k in 0..nz {
                acc += model.dm[k] * model.cp[k] * model.t[k];
                v.push(acc);
            }
            v
        } else {
            Vec::new()
        };
        let j_rot_dm_suffix = if need_j_rot_in && model.controls.rotation_flag {
            // `dot_product(s% j_rot(k:nz), s% dm(k:nz))`
            // (`star/private/profile_getval.f90:1439, 1446`): gfortran sums
            // the products from `k` up to `nz` in order.
            let mut v = vec![0.0; nz];
            for (k, vk) in v.iter_mut().enumerate() {
                let mut acc = 0.0;
                for i in k..nz {
                    acc += model
                        .j_rot
                        .get(i)
                        .copied()
                        .ok_or_else(|| unset_at("j_rot", i))?
                        * model.dm[i];
                }
                *vk = acc;
            }
            v
        } else {
            Vec::new()
        };
        let extra_heat_dm_suffix = if need_extra_l {
            // `dot_product(s% dm(k:nz), s% extra_heat(k:nz)%val)`
            // (`star/private/profile_getval.f90:1095, 1098`), summed from `k`
            // up to `nz` in order.
            let mut v = vec![0.0; nz];
            for (k, vk) in v.iter_mut().enumerate() {
                let mut acc = 0.0;
                for i in k..nz {
                    acc += model.dm[i]
                        * model
                            .aux
                            .extra_heat
                            .get(i)
                            .copied()
                            .ok_or_else(|| unset_at("extra_heat", i))?;
                }
                *vk = acc;
            }
            v
        } else {
            Vec::new()
        };
        let (acoustic_depth, acoustic_radius) = if need_ac {
            if model.aux.dr_div_csound.len() < nz {
                return Err(unset_at(
                    "dr_div_csound",
                    model.aux.dr_div_csound.len(),
                ));
            }
            let dr_cs = &model.aux.dr_div_csound[..nz];
            for (j, &x) in dr_cs.iter().enumerate() {
                if x.is_nan() {
                    return Err(unset_at("dr_div_csound", j));
                }
            }
            let mut ad = Vec::with_capacity(nz);
            let mut acc_d = 0.0;
            for &x in dr_cs {
                ad.push(acc_d);
                acc_d += x;
            }
            // `sum(s% dr_div_csound(k:nz))`
            // (`star/private/profile_getval.f90:671, 673, 682`): gfortran
            // adds from `k` up to `nz` in order.
            let ar: Vec<f64> = (0..nz)
                .map(|k| {
                    let mut acc = 0.0;
                    for &x in &dr_cs[k..] {
                        acc += x;
                    }
                    acc
                })
                .collect();
            (ad, ar)
        } else {
            (Vec::new(), Vec::new())
        };
        let (photosphere_acoustic_r, nu_max) = if need_phot_ac_r || need_nu_max
        {
            let astero = eval_astero_report_scalars(model, &ctx.phot);
            (astero.0, astero.2)
        } else {
            (0.0, 0.0)
        };
        let cno_slots = [
            resolve_iso_slot(model, "c12").ok().and_then(|(_, s)| s),
            resolve_iso_slot(model, "n14").ok().and_then(|(_, s)| s),
            resolve_iso_slot(model, "o16").ok().and_then(|(_, s)| s),
        ];
        let h_he_slots = [
            resolve_iso_slot(model, "h1").ok().and_then(|(_, s)| s),
            resolve_iso_slot(model, "he4").ok().and_then(|(_, s)| s),
        ];
        Ok(Self {
            dm_prefix,
            dq_prefix,
            ergs_error_prefix,
            thermal_time_num_prefix,
            j_rot_dm_suffix,
            extra_heat_dm_suffix,
            acoustic_depth,
            acoustic_radius,
            photosphere_acoustic_r,
            nu_max,
            cno_slots,
            h_he_slots,
        })
    }
}

/// Evaluates one scalar profile column at zero-based zone `k`
/// (`getval_for_profile` in `star/private/profile_getval.f90:263-2464`).
///
/// Every column reads the model field upstream reads. Where SPYRES never set
/// that field, or does not compute it yet, the column returns an error
/// instead of a value (`#169`, `#1616`).
///
/// # Errors
/// [`StarError::InvalidInput`] as described above.
#[allow(clippy::too_many_lines)]
pub(crate) fn eval_profile_scalar(
    name: &'static str,
    model: &StarModel,
    ctx: &StepReportContext,
    prefixes: &ProfilePrefixCache,
    k: usize,
) -> Result<MesaCellValue, StarError> {
    let nz = model.nz;
    // Zone `kk` of a per-zone array, or an error naming this column when
    // SPYRES never filled it.
    let unset_at = |array: &str, kk: usize| unset_zone(name, array, kk);
    let r_surf = model.r[0];
    let dr = if k + 1 == nz {
        model.r[k] - model.r_center
    } else {
        model.r[k] - model.r[k + 1]
    };
    let v_k = if model.controls.u_flag {
        model.u[k]
    } else if model.controls.v_flag {
        model.v[k]
    } else {
        0.0
    };
    let cs_f = csound_face_at(model, k);
    let mix_code = model.mixing_type[k].code();
    let d_non_rot = || {
        ctx.d_mix_non_rotation
            .get(k)
            .copied()
            .ok_or_else(|| unset_at("D_mix_non_rotation", k))
    };

    let val = match name {
        "zone" | "k" => MesaCellValue::Int((k + 1) as i64),
        "mixing_type" | "mix_type" => MesaCellValue::Int(i64::from(mix_code)),
        // `star/private/profile_getval.f90:1216-1219`: pre-overshoot MLT type.
        "mlt_mixing_type" => MesaCellValue::Int(i64::from(
            model
                .aux
                .mixing
                .mlt_mixing_type
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("mlt_mixing_type", k))?
                .code(),
        )),

        "mass" => MesaCellValue::Float(model.m[k] / M_SUN),
        "log_mass" | "logM" => {
            MesaCellValue::Float(safe_log10(model.m[k] / M_SUN))
        }
        "mass_grams" => MesaCellValue::Float(model.m[k]),
        "mmid" => MesaCellValue::Float(
            (model.m_center + model.xmstar * (model.q[k] - 0.5 * model.dq[k]))
                / M_SUN,
        ),
        "dm" => MesaCellValue::Float(model.dm[k]),
        "dm_bar" => MesaCellValue::Float(model.dm_bar[k]),
        "m_grav" => MesaCellValue::Float(model.m_grav[k] / M_SUN),
        "m_grav_div_m_baryonic" => {
            MesaCellValue::Float(model.m_grav[k] / model.m[k])
        }
        "mass_correction_factor" => {
            MesaCellValue::Float(model.aux.mass_correction[k])
        }

        "q" => MesaCellValue::Float(model.q[k]),
        "log_q" => MesaCellValue::Float(safe_log10(model.q[k])),
        "dq" => MesaCellValue::Float(model.dq[k]),
        "log_dq" | "logdq" => MesaCellValue::Float(safe_log10(model.dq[k])),
        "dq_ratio" => MesaCellValue::Float(if k == 0 || k + 1 == nz {
            1.0
        } else {
            model.dq[k - 1] / model.dq[k]
        }),
        "xm" => MesaCellValue::Float(prefixes.dm_prefix[k] / M_SUN),
        "logxm" => {
            MesaCellValue::Float(safe_log10(prefixes.dm_prefix[k] / M_SUN))
        }
        "xq" => MesaCellValue::Float(prefixes.dq_prefix[k]),
        "logxq" => MesaCellValue::Float(safe_log10(prefixes.dq_prefix[k])),

        "radius" => MesaCellValue::Float(model.r[k] / R_SUN),
        "radius_cm" => MesaCellValue::Float(model.r[k]),
        "radius_km" => MesaCellValue::Float(model.r[k] * 1.0e-5),
        "rmid" => MesaCellValue::Float(model.rmid[k] / R_SUN),
        "logR_cm" => MesaCellValue::Float(safe_log10(model.r[k])),
        "logR" => MesaCellValue::Float(safe_log10(model.r[k] / R_SUN)),
        "r_div_R" => MesaCellValue::Float(model.r[k] / r_surf),
        "dr" => MesaCellValue::Float(dr),
        "log_dr" => MesaCellValue::Float(safe_log10(dr)),
        "dlogR" => MesaCellValue::Float(
            (if k + 1 == nz {
                // MESA 26.4.1 object __profile_getval_MOD_getval_for_profile+0xba19: operand order per `maxsd`/`minsd` (#1301).
                model.ln_r[k]
                    - spyres_math::log(f_max_mesa(model.r_center, 1.0))
            } else {
                model.ln_r[k] - model.ln_r[k + 1]
            }) / LN10,
        ),
        "xr" => MesaCellValue::Float((model.r[0] - model.r[k]) / R_SUN),
        "xr_cm" => MesaCellValue::Float(model.r[0] - model.r[k]),
        "xr_div_R" => MesaCellValue::Float((model.r[0] - model.r[k]) / r_surf),

        "temperature" => MesaCellValue::Float(model.t[k]),
        "logT" => MesaCellValue::Float(model.ln_t[k] / LN10),
        "logT_face" => MesaCellValue::Float(if k == 0 {
            safe_log10(model.t_surf)
        } else {
            (model.dq[k - 1] * model.ln_t[k] + model.dq[k] * model.ln_t[k - 1])
                / (model.dq[k - 1] + model.dq[k])
                / LN10
        }),
        // `p_logT_bb` (`star/private/profile_getval.f90:880-882`).
        "logT_bb" => MesaCellValue::Float(safe_log10(spyres_math::pow(
            model.lum[k] / (FOUR_PI * model.r[k] * model.r[k] * BOLTZ_SIGMA),
            0.25,
        ))),
        "density" | "rho" => MesaCellValue::Float(model.rho[k]),
        "logRho" => MesaCellValue::Float(model.lnd[k] / LN10),
        "pgas" => MesaCellValue::Float(model.pgas[k]),
        "logPgas" => MesaCellValue::Float(model.ln_pgas[k] / LN10),
        "prad" => MesaCellValue::Float(model.prad[k]),
        "pressure" => MesaCellValue::Float(model.peos[k]),
        "logP" => MesaCellValue::Float(model.ln_peos[k] / LN10),
        "pgas_div_ptotal" | "pgas_div_p" => {
            MesaCellValue::Float(model.pgas[k] / model.peos[k])
        }
        "prad_div_pgas" => MesaCellValue::Float(model.prad[k] / model.pgas[k]),

        "energy" | "cell_specific_IE" => MesaCellValue::Float(model.energy[k]),
        "logE" => MesaCellValue::Float(model.ln_e[k] / LN10),
        // `val = s% entropy(k)` (`profile_getval.f90:993-994`): CGS
        // `exp(lnS)` after `micro.f90:470`, kerg per baryon after `do_report`
        // (`report.f90:278`); a profile written before the first report
        // prints the CGS value.
        "entropy" => MesaCellValue::Float(model.entropy[k]),
        "logS" => MesaCellValue::Float(model.ln_s[k] / LN10),
        "grada" => MesaCellValue::Float(model.grada[k]),
        "dE_dRho" => MesaCellValue::Float(model.eos_res[k][I_DE_DRHO]),
        "cv" => MesaCellValue::Float(model.cv[k]),
        "cp" => MesaCellValue::Float(model.cp[k]),
        "chiRho" => MesaCellValue::Float(model.chi_rho[k]),
        "chiT" => MesaCellValue::Float(model.chi_t[k]),
        "gamma1" => MesaCellValue::Float(model.gamma1[k]),
        "gamma3" => MesaCellValue::Float(model.gamma3[k]),
        "eta" => MesaCellValue::Float(model.eta[k]),
        "gam" => MesaCellValue::Float(model.gam[k]),
        "mu" => MesaCellValue::Float(model.mu[k]),
        "abar" => MesaCellValue::Float(model.abar[k]),
        "zbar" => MesaCellValue::Float(model.zbar[k]),
        "z2bar" => MesaCellValue::Float(model.z2bar[k]),
        "ye" => MesaCellValue::Float(model.ye[k]),
        "free_e" => MesaCellValue::Float(spyres_math::exp(model.lnfree_e[k])),
        "logfree_e" => MesaCellValue::Float(model.lnfree_e[k] / LN10),
        "csound" => MesaCellValue::Float(model.csound[k]),
        "csound_face" | "cs_at_cell_bdy" => MesaCellValue::Float(cs_f),
        "log_csound" => MesaCellValue::Float(safe_log10(model.csound[k])),
        "dr_div_cs" => MesaCellValue::Float(dr / model.csound[k]),
        "log_dr_div_cs" => {
            MesaCellValue::Float(safe_log10(dr / model.csound[k]))
        }
        "dt_cs_div_dr" => MesaCellValue::Float(model.dt * model.csound[k] / dr),
        "log_dt_cs_div_dr" => {
            MesaCellValue::Float(safe_log10(model.dt * model.csound[k] / dr))
        }

        "x" | "x_mass_fraction_H" => MesaCellValue::Float(model.xh_mass[k]),
        "log_x" => MesaCellValue::Float(safe_log10(model.xh_mass[k])),
        "y" | "y_mass_fraction_He" => MesaCellValue::Float(model.yhe_mass[k]),
        "log_y" => MesaCellValue::Float(safe_log10(model.yhe_mass[k])),
        "z" | "z_mass_fraction_metals" => MesaCellValue::Float(model.z_mass[k]),
        "log_z" => MesaCellValue::Float(safe_log10(model.z_mass[k])),

        "luminosity" | "L" => MesaCellValue::Float(model.lum[k] / L_SUN),
        // `p_logL` in `star/private/profile_getval.f90:485-486`: `safe_log10(max(1d-12, s% L(k)/Lsun))`.
        "logL" => MesaCellValue::Float(safe_log10(f_max_mesa(
            1.0e-12,
            model.lum[k] / L_SUN,
        ))),
        "lum_erg_s" => MesaCellValue::Float(model.lum[k]),
        "log_abs_lum_erg_s" => {
            MesaCellValue::Float(safe_log10(model.lum[k].abs()))
        }
        "eps_nuc" => MesaCellValue::Float(model.eps_nuc[k]),
        "log_abs_eps_nuc" => {
            MesaCellValue::Float(safe_log10(model.eps_nuc[k].abs()))
        }
        "eps_nuc_neu_total" => MesaCellValue::Float(model.eps_nuc_neu_total[k]),
        "non_nuc_neu" => MesaCellValue::Float(model.non_nuc_neu[k]),
        "nonnucneu_plas" => MesaCellValue::Float(
            model
                .aux
                .nonnucneu_channels
                .get(k)
                .map(|c| c[0])
                .ok_or_else(|| unset_at("nonnucneu_channels", k))?,
        ),
        "nonnucneu_brem" => MesaCellValue::Float(
            model
                .aux
                .nonnucneu_channels
                .get(k)
                .map(|c| c[1])
                .ok_or_else(|| unset_at("nonnucneu_channels", k))?,
        ),
        "nonnucneu_phot" => MesaCellValue::Float(
            model
                .aux
                .nonnucneu_channels
                .get(k)
                .map(|c| c[2])
                .ok_or_else(|| unset_at("nonnucneu_channels", k))?,
        ),
        "nonnucneu_pair" => MesaCellValue::Float(
            model
                .aux
                .nonnucneu_channels
                .get(k)
                .map(|c| c[3])
                .ok_or_else(|| unset_at("nonnucneu_channels", k))?,
        ),
        "nonnucneu_reco" => MesaCellValue::Float(
            model
                .aux
                .nonnucneu_channels
                .get(k)
                .map(|c| c[4])
                .ok_or_else(|| unset_at("nonnucneu_channels", k))?,
        ),
        "eps_grav" => MesaCellValue::Float(model.eps_grav_ad[k].val),
        // `star/private/profile_getval.f90:1202-1203`
        "dm_eps_grav" => {
            MesaCellValue::Float(model.eps_grav_ad[k].val * model.dm[k])
        }
        "signed_log_eps_grav" => {
            MesaCellValue::Float(signed_log(model.eps_grav_ad[k].val))
        }
        "eps_mdot" => MesaCellValue::Float(model.eps_mdot[k]),
        "ergs_mdot" => {
            MesaCellValue::Float(model.eps_mdot[k] * model.dm[k] * model.dt)
        }
        "ergs_error" => MesaCellValue::Float(
            model
                .aux
                .ergs_error
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("ergs_error", k))?,
        ),
        "eps_grav_plus_eps_mdot" => {
            MesaCellValue::Float(model.eps_grav_ad[k].val + model.eps_mdot[k])
        }
        "ergs_eps_grav_plus_eps_mdot" => MesaCellValue::Float(
            (model.eps_grav_ad[k].val + model.eps_mdot[k])
                * model.dm[k]
                * model.dt,
        ),
        "extra_heat" => MesaCellValue::Float(model.aux.extra_heat[k]),
        "net_nuclear_energy" => {
            let en = model.eps_nuc[k] - model.non_nuc_neu[k];
            MesaCellValue::Float(signed_log(en))
        }
        // `p_net_energy` in `star/private/profile_getval.f90:479-481`.
        "net_energy" => {
            let en = model.eps_nuc[k] - model.non_nuc_neu[k]
                + model.eps_grav_ad[k].val;
            MesaCellValue::Float(signed_log(en))
        }
        // `p_signed_log_power` in `star/private/profile_getval.f90:482-484`.
        "signed_log_power" => MesaCellValue::Float(signed_log(model.lum[k])),

        "opacity" => MesaCellValue::Float(model.opacity[k]),
        "log_opacity" | "log_kap" => {
            MesaCellValue::Float(safe_log10(model.opacity[k]))
        }
        "kap_frac_lowT" => MesaCellValue::Float(
            model
                .aux
                .kap_frac
                .get(k)
                .map(|f| f[0])
                .ok_or_else(|| unset_at("kap_frac", k))?,
        ),
        "kap_frac_highT" => MesaCellValue::Float(
            model
                .aux
                .kap_frac
                .get(k)
                .map(|f| f[1])
                .ok_or_else(|| unset_at("kap_frac", k))?,
        ),
        "kap_frac_Type2" => MesaCellValue::Float(
            model
                .aux
                .kap_frac
                .get(k)
                .map(|f| f[2])
                .ok_or_else(|| unset_at("kap_frac", k))?,
        ),
        "kap_frac_Compton" => MesaCellValue::Float(
            model
                .aux
                .kap_frac
                .get(k)
                .map(|f| f[3])
                .ok_or_else(|| unset_at("kap_frac", k))?,
        ),
        "eos_frac_OPAL_SCVH" => {
            MesaCellValue::Float(model.eos_res[k][I_FRAC_OPAL_SCVH])
        }
        "eos_frac_HELM" => MesaCellValue::Float(model.eos_res[k][I_FRAC_HELM]),
        "eos_frac_Skye" => MesaCellValue::Float(model.eos_res[k][I_FRAC_SKYE]),
        "eos_frac_PC" => MesaCellValue::Float(model.eos_res[k][I_FRAC_PC]),
        "eos_frac_FreeEOS" => {
            MesaCellValue::Float(model.eos_res[k][I_FRAC_FREE_EOS])
        }
        "eos_frac_CMS" => MesaCellValue::Float(model.eos_res[k][I_FRAC_CMS]),
        "eos_frac_ideal" => {
            MesaCellValue::Float(model.eos_res[k][I_FRAC_IDEAL])
        }
        "tau" => MesaCellValue::Float(model.tau[k]),
        // `safe_log(s% tau(k))/ln10` (`star/private/profile_getval.f90:833`).
        "logtau" => MesaCellValue::Float(safe_log(model.tau[k]) / LN10),
        "xtau" => MesaCellValue::Float(model.tau[nz - 1] - model.tau[k]),
        "xlogtau" => {
            MesaCellValue::Float(safe_log10(model.tau[nz - 1] - model.tau[k]))
        }
        "logtau_sub_xlogtau" => MesaCellValue::Float(
            safe_log10(model.tau[k])
                - safe_log10(model.tau[nz - 1] - model.tau[k]),
        ),

        "gradT" => MesaCellValue::Float(model.gradt[k]),
        "gradr" => MesaCellValue::Float(model.gradr[k]),
        "gradL" => MesaCellValue::Float(model.gradl[k]),
        "diff_grads" => MesaCellValue::Float(model.gradr[k] - model.gradl[k]),
        "log_diff_grads" => MesaCellValue::Float(safe_log10(
            (model.gradr[k] - model.gradl[k]).abs(),
        )),
        "gradT_sub_grada" => {
            // `s% grada_face(k)` (`profile_getval.f90:1427-1428, 1652-1659`).
            let ga = model.aux.mixing.grada_face[k];
            MesaCellValue::Float(model.gradt[k] - ga)
        }
        "grada_sub_gradT" => {
            // `s% grada_face(k)` (`profile_getval.f90:1427-1428, 1652-1659`).
            let ga = model.aux.mixing.grada_face[k];
            MesaCellValue::Float(ga - model.gradt[k])
        }
        "gradr_sub_grada" => {
            // `s% grada_face(k)` (`profile_getval.f90:1427-1428, 1652-1659`).
            let ga = model.aux.mixing.grada_face[k];
            MesaCellValue::Float(model.gradr[k] - ga)
        }
        "gradT_div_grada" => {
            // `s% grada_face(k)` (`profile_getval.f90:1427-1428, 1652-1659`).
            let ga = model.aux.mixing.grada_face[k];
            MesaCellValue::Float(model.gradt[k] / ga)
        }
        // `p_scale_height` vs `p_pressure_scale_height{_cm}` (`profile_getval.f90:1419-1426`).
        "scale_height" => MesaCellValue::Float(model.scale_height[k] / R_SUN),
        "pressure_scale_height" => {
            let denom = model.rho[k] * model.grav[k];
            let hp_cm = if denom == 0.0 {
                0.0
            } else {
                model.peos[k] / denom
            };
            MesaCellValue::Float(hp_cm / R_SUN)
        }
        "pressure_scale_height_cm" => {
            let denom = model.rho[k] * model.grav[k];
            MesaCellValue::Float(if denom == 0.0 {
                0.0
            } else {
                model.peos[k] / denom
            })
        }
        // `star/private/profile_getval.f90:1220-1221`
        "mlt_mixing_length" => MesaCellValue::Float(
            model
                .aux
                .mixing
                .mlt_mixing_length
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("mlt_mixing_length", k))?,
        ),
        "conv_vel" => MesaCellValue::Float(model.conv_vel[k]),
        "log_conv_vel" => MesaCellValue::Float(safe_log10(model.conv_vel[k])),
        "conv_vel_div_csound" => MesaCellValue::Float(model.conv_vel[k] / cs_f),
        "log_D_mix" => MesaCellValue::Float(safe_log10(model.d_mix[k])),
        "log_mlt_D_mix" => MesaCellValue::Float(safe_log10(model.mlt_d[k])),
        "log_mlt_Gamma" => MesaCellValue::Float(safe_log10(model.mlt_gamma[k])),
        "log_sig_mix" => MesaCellValue::Float(safe_log10(model.sig[k])),
        // `p_log_D_{conv,semi,ovr,thrm}` use `D_mix_non_rotation(k)` (`profile_getval.f90:1263-1299`).
        "log_D_conv" => MesaCellValue::Float(
            if model.mixing_type[k] == MixingType::ConvectiveMixing {
                safe_log10(d_non_rot()?)
            } else {
                -99.0
            },
        ),
        "log_D_semi" => MesaCellValue::Float(
            if model.mixing_type[k] == MixingType::SemiconvectiveMixing {
                safe_log10(d_non_rot()?)
            } else {
                -99.0
            },
        ),
        "log_D_ovr" => MesaCellValue::Float(
            if model.mixing_type[k] == MixingType::OvershootMixing {
                safe_log10(d_non_rot()?)
            } else {
                -99.0
            },
        ),
        "log_D_thrm" => MesaCellValue::Float(
            if model.mixing_type[k] == MixingType::ThermohalineMixing {
                safe_log10(d_non_rot()?)
            } else {
                -99.0
            },
        ),
        "log_D_minimum" => MesaCellValue::Float(
            if model.mixing_type[k] == MixingType::MinimumMixing {
                safe_log10(model.d_mix[k])
            } else {
                -99.0
            },
        ),

        // `p_brunt_*` gated on `calculate_Brunt_N2` (`profile_getval.f90:2077-2156`).
        "brunt_B" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                model.brunt_b[k]
            } else {
                0.0
            })
        }
        "brunt_N2" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                model.brunt_n2[k]
            } else {
                0.0
            })
        }
        "brunt_N2_composition_term" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                model.aux.brunt_n2_composition_term[k]
            } else {
                0.0
            })
        }
        "brunt_N2_structure_term" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                model.brunt_n2[k] - model.aux.brunt_n2_composition_term[k]
            } else {
                0.0
            })
        }
        "brunt_A" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                model.brunt_n2[k] * model.r[k] / model.grav[k]
            } else {
                0.0
            })
        }
        "brunt_N2_dimensionless" | "brunt_N_dimensionless" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                let omega_dyn2 = 3.0 * model.cgrav[0] * model.m_grav[0]
                    / spyres_math::pow3(model.r[0]);
                if name == "brunt_N2_dimensionless" {
                    model.brunt_n2[k] / omega_dyn2
                } else {
                    (f_max_mesa(0.0, model.brunt_n2[k]) / omega_dyn2).sqrt()
                }
            } else {
                0.0
            })
        }
        "brunt_N" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                // MESA 26.4.1 object __profile_getval_MOD_getval_for_profile+0x17e7: operand order per `maxsd`/`minsd` (#1301).
                f_max_mesa(0.0, model.brunt_n2[k]).sqrt()
            } else {
                0.0
            })
        }
        "brunt_frequency" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                // MESA 26.4.1 object __profile_getval_MOD_getval_for_profile+0x1a49: operand order per `maxsd`/`minsd` (#1301).
                (SECDAY / TWO_PI) * f_max_mesa(0.0, model.brunt_n2[k]).sqrt()
            } else {
                0.0
            })
        }
        "log_brunt_nu" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                // MESA 26.4.1 object __profile_getval_MOD_getval_for_profile+0x17e7: operand order per `maxsd`/`minsd` (#1301).
                safe_log10(
                    (1.0e6 / TWO_PI)
                        * f_max_mesa(0.0, model.brunt_n2[k]).sqrt(),
                )
            } else {
                0.0
            })
        }
        "sign_brunt_N2" => {
            MesaCellValue::Float(if !model.controls.calculate_brunt_n2 {
                0.0
            } else if model.brunt_n2[k] < 0.0 {
                -1.0
            } else {
                1.0
            })
        }
        "lamb_S" => MesaCellValue::Float(2.0_f64.sqrt() * cs_f / model.r[k]),
        // `2d0*pow2(s% csound_face(k)/s% r(k))`
        // (`star/private/profile_getval.f90:2133`).
        "lamb_S2" => {
            MesaCellValue::Float(2.0 * spyres_math::pow2(cs_f / model.r[k]))
        }
        "log_lamb_Sl1" | "log_lamb_Sl2" | "log_lamb_Sl3" | "log_lamb_Sl10" => {
            let l_factor = match name {
                "log_lamb_Sl1" => 2.0_f64,
                "log_lamb_Sl2" => 6.0_f64,
                "log_lamb_Sl3" => 12.0_f64,
                _ => 110.0_f64,
            };
            let nu_lamb_uhz =
                (1.0e6 / TWO_PI) * l_factor.sqrt() * cs_f / model.r[k];
            MesaCellValue::Float(safe_log10(nu_lamb_uhz))
        }
        "grav" => MesaCellValue::Float(model.grav[k]),
        "log_g" => MesaCellValue::Float(safe_log10(model.grav[k])),

        "v" | "velocity" => MesaCellValue::Float(v_k),
        "v_kms" | "vel_km_per_s" => MesaCellValue::Float(v_k * 1.0e-5),
        "u" => MesaCellValue::Float(if model.controls.u_flag {
            model.u[k]
        } else {
            0.0
        }),
        "u_face" => MesaCellValue::Float(if model.controls.u_flag {
            model.aux.u_face_ad[k].val
        } else {
            0.0
        }),
        // `val = s% v_div_csound(k)` (`star/private/profile_getval.f90:
        // 981-984`), set by `do_report` (`star/private/report.f90:316`).
        "v_div_csound" | "v_div_cs" => {
            MesaCellValue::Float(read_stored_v_div_csound(model, k)?)
        }
        "v_div_r" => {
            let vf = if model.controls.u_flag {
                model.aux.u_face_ad[k].val
            } else if model.controls.v_flag {
                model.v[k]
            } else {
                0.0
            };
            MesaCellValue::Float(vf / model.r[k])
        }
        // `p_v_div_vesc` (`u(k)`) vs `p_v_div_v_escape` (`u_face_ad(k)%val`) (`star/private/profile_getval.f90:967-980`).
        "v_div_vesc" => {
            let vesc = (2.0 * model.cgrav[k] * model.m[k] / model.r[k]).sqrt();
            MesaCellValue::Float(if vesc > 0.0 { v_k / vesc } else { 0.0 })
        }
        "v_div_v_escape" => {
            let vf = if model.controls.u_flag {
                model.aux.u_face_ad[k].val
            } else if model.controls.v_flag {
                model.v[k]
            } else {
                0.0
            };
            let vesc = (2.0 * model.cgrav[k] * model.m[k] / model.r[k]).sqrt();
            MesaCellValue::Float(if vesc > 0.0 { vf / vesc } else { 0.0 })
        }

        "omega" => MesaCellValue::Float(if model.controls.rotation_flag {
            model.omega[k]
        } else {
            0.0
        }),
        "log_omega" => {
            MesaCellValue::Float(safe_log10(if model.controls.rotation_flag {
                model.omega[k]
            } else {
                0.0
            }))
        }
        // `p_omega_crit` & `p_omega_div_omega_crit` (`profile_getval.f90:1515-1525`).
        "omega_crit" => {
            MesaCellValue::Float(eval_upstream_omega_crit(model, k))
        }
        "omega_div_omega_crit" => {
            MesaCellValue::Float(if model.controls.rotation_flag {
                let wc = eval_upstream_omega_crit(model, k);
                if wc > 0.0 {
                    model.omega[k] / wc
                } else {
                    0.0
                }
            } else {
                0.0
            })
        }
        "j_rot" => MesaCellValue::Float(if model.controls.rotation_flag {
            model.j_rot[k]
        } else {
            0.0
        }),
        // `p_log_j_rot` (`star/private/profile_getval.f90:1435-1436, 2433-2446`, `#690`):
        // signed `if_rot(s% j_rot, k)` passed to `safe_log10` without `abs`.
        "log_j_rot" => MesaCellValue::Float(safe_log10(if_rot(
            model,
            &model.j_rot,
            k,
            0.0,
        )?)),
        "i_rot" => MesaCellValue::Float(if model.controls.rotation_flag {
            model.aux.i_rot[k]
        } else {
            0.0
        }),
        "v_rot" => MesaCellValue::Float(if model.controls.rotation_flag {
            let (re, _) = equatorial_and_polar_r_cm(model, k);
            model.omega[k] * re * 1.0e-5
        } else {
            0.0
        }),
        // `star/private/profile_getval.f90:1482-1485`: alt=1.0 if !rot.
        "fp_rot" => MesaCellValue::Float(if model.controls.rotation_flag {
            model.aux.fp_rot[k]
        } else {
            1.0
        }),
        "ft_rot" => MesaCellValue::Float(if model.controls.rotation_flag {
            model.aux.ft_rot[k]
        } else {
            1.0
        }),
        "r_equatorial" => {
            MesaCellValue::Float(equatorial_and_polar_r_cm(model, k).0 / R_SUN)
        }
        "r_polar" => {
            MesaCellValue::Float(equatorial_and_polar_r_cm(model, k).1 / R_SUN)
        }
        // `star/private/profile_getval.f90:1511-1514`
        "r_e_div_r_p" => {
            MesaCellValue::Float(if model.controls.rotation_flag {
                let (re, rp) = equatorial_and_polar_r_cm(model, k);
                if rp > 1.0 {
                    re / rp
                } else {
                    0.0
                }
            } else {
                0.0
            })
        }
        "log_r_equatorial" => MesaCellValue::Float(safe_log10(
            equatorial_and_polar_r_cm(model, k).0 / R_SUN,
        )),
        "log_r_polar" => MesaCellValue::Float(safe_log10(
            equatorial_and_polar_r_cm(model, k).1 / R_SUN,
        )),

        // `p_*_RTI` (`profile_getval.f90:1321-1356`).
        "alpha_RTI" => MesaCellValue::Float(if model.controls.rti_flag {
            model.aux.alpha_rti[k]
        } else {
            0.0
        }),
        "log_alpha_RTI" => MesaCellValue::Float(if model.controls.rti_flag {
            safe_log10(model.aux.alpha_rti[k])
        } else {
            0.0
        }),
        "eta_RTI" => MesaCellValue::Float(if model.controls.rti_flag {
            model.aux.eta_rti[k]
        } else {
            0.0
        }),
        "log_eta_RTI" => MesaCellValue::Float(if model.controls.rti_flag {
            safe_log10(model.aux.eta_rti[k].abs())
        } else {
            0.0
        }),
        "log_sig_RTI" => MesaCellValue::Float(if model.controls.rti_flag {
            safe_log10(model.aux.sig_rti[k])
        } else {
            0.0
        }),
        "dPdr_dRhodr_info" => {
            MesaCellValue::Float(if model.controls.rti_flag {
                model.aux.dpdr_drhodr_info[k]
            } else {
                0.0
            })
        }
        "log_source_plus_alpha_RTI" => {
            MesaCellValue::Float(if model.controls.rti_flag {
                safe_log10(model.aux.source_plus_alpha_rti[k])
            } else {
                0.0
            })
        }
        "log_source_minus_alpha_RTI" => {
            MesaCellValue::Float(if model.controls.rti_flag {
                safe_log10(model.aux.source_minus_alpha_rti[k].abs())
            } else {
                0.0
            })
        }
        // `profile_getval.f90:1285-1290, 1311-1319, 1332-1344, 2222-2228`.
        "dudt_RTI" => MesaCellValue::Float(if model.controls.rti_flag {
            model.aux.dudt_rti[k]
        } else {
            0.0
        }),
        "dedt_RTI" => MesaCellValue::Float(if model.controls.rti_flag {
            model.aux.dedt_rti[k]
        } else {
            0.0
        }),
        "boost_for_eta_RTI" => {
            MesaCellValue::Float(if model.controls.rti_flag {
                model.aux.boost_for_eta_rti[k]
            } else {
                0.0
            })
        }
        "log_boost_for_eta_RTI" => {
            MesaCellValue::Float(if model.controls.rti_flag {
                safe_log10(model.aux.boost_for_eta_rti[k].abs())
            } else {
                0.0
            })
        }
        "lambda_RTI" => MesaCellValue::Float(if model.controls.rti_flag {
            model.aux.alpha_rti[k].sqrt() * model.r[k]
        } else {
            0.0
        }),
        "log_lambda_RTI_div_Hrho" => {
            MesaCellValue::Float(if model.controls.rti_flag {
                safe_log10(
                    model.aux.alpha_rti[k].sqrt() * model.r[k] / model.rho[k]
                        * model.aux.drhodr_info[k].abs(),
                )
            } else {
                0.0
            })
        }
        "dPdr_info" => MesaCellValue::Float(if model.controls.rti_flag {
            model.aux.dpdr_info[k]
        } else {
            0.0
        }),
        "dRhodr_info" => MesaCellValue::Float(if model.controls.rti_flag {
            model.aux.drhodr_info[k]
        } else {
            0.0
        }),
        "log_D_rayleigh_taylor" => {
            MesaCellValue::Float(if model.controls.rti_flag {
                safe_log10(model.aux.eta_rti[k])
            } else {
                -99.0
            })
        }
        "RTI_du_diffusion_kick" => {
            MesaCellValue::Float(if model.controls.u_flag {
                model.aux.rti_du_diffusion_kick[k]
            } else {
                0.0
            })
        }
        "log_du_kick_div_du" => {
            let mut val = 0.0;
            if model.controls.u_flag && k > 0 {
                let u_face = model.aux.u_face_ad[k].val;
                if u_face.abs() > 1.0 {
                    val = safe_log10(
                        (model.aux.rti_du_diffusion_kick[k] / u_face).abs(),
                    );
                }
            }
            MesaCellValue::Float(val)
        }

        // `p_log_L_div_Ledd` vs `p_log_Lrad_div_Ledd` (`profile_getval.f90:456-457, 491-492`).
        "log_L_div_Ledd" => {
            let ledd = get_ledd(model, k);
            let ratio = model.lum[k] / ledd;
            MesaCellValue::Float(safe_log10(f_max_mesa(1.0e-12, ratio)))
        }
        "log_Lrad_div_Ledd" => MesaCellValue::Float(safe_log10(
            crate::io::report::lrad_div_ledd_in_range(model, k),
        )),
        // `p_log_Ledd` (`star/private/profile_getval.f90:487-488`).
        "log_Ledd" => {
            MesaCellValue::Float(safe_log10(get_ledd(model, k) / L_SUN))
        }
        // `p_Frad_div_cUrad` (`profile_getval.f90:420-422`).
        "Frad_div_cUrad" => {
            let r = model.r[k];
            MesaCellValue::Float(
                ((model.lum[k] - model.aux.mixing.l_conv[k])
                    / (FOUR_PI * (r * r)))
                    / (spyres_const::CLIGHT * model.prad[k] * 3.0),
            )
        }
        // `p_log_J_inside`: `dot_product(j_rot(k:nz), dm(k:nz))` with
        // rotation, else -99 (`profile_getval.f90:1437-1442`).
        "log_J_inside" => {
            MesaCellValue::Float(if model.controls.rotation_flag {
                let mut sum = 0.0;
                for i in k..model.nz {
                    sum += model.j_rot[i] * model.dm[i];
                }
                safe_log10(sum)
            } else {
                -99.0
            })
        }
        // `p_log_am_nu`: `if_rot(am_nu_rot)? + if_rot(am_nu_non_rot)?`, both 0
        // without rotation (`profile_getval.f90:1500-1501, 2433-2446`).
        "log_am_nu" => {
            MesaCellValue::Float(safe_log10(if model.controls.rotation_flag {
                model.aux.am_nu_rot[k] + model.aux.am_nu_non_rot[k]
            } else {
                0.0
            }))
        }

        "eps_nuc_plus_nuc_neu" => {
            MesaCellValue::Float(model.eps_nuc[k] + model.eps_nuc_neu_total[k])
        }
        "logS_per_baryon" => MesaCellValue::Float(
            model.ln_s[k] / LN10 + spyres_math::log10(spyres_const::AMU),
        ),
        "cgrav_factor" => {
            MesaCellValue::Float(model.cgrav[k] / spyres_const::STANDARD_CGRAV)
        }
        "logQ" => MesaCellValue::Float(
            model.lnd[k] / LN10 - 2.0 * model.ln_t[k] / LN10 + 12.0,
        ),
        // `eval_cell_section_total_energy(s,k,k)/s% dm(k)`
        // (`star/private/profile_getval.f90:2022-2023`).
        "total_energy" => MesaCellValue::Float(
            cell_section_total_energy(model, k) / model.dm[k],
        ),
        "acoustic_radius" => MesaCellValue::Float(prefixes.acoustic_radius[k]),
        "log_acoustic_radius" => {
            MesaCellValue::Float(safe_log10(prefixes.acoustic_radius[k]))
        }
        "acoustic_depth" => MesaCellValue::Float(prefixes.acoustic_depth[k]),
        "log_acoustic_depth" => {
            MesaCellValue::Float(safe_log10(prefixes.acoustic_depth[k]))
        }
        "acoustic_r_div_R_phot" => {
            // `sum(s% dr_div_csound(k:nz))/s% photosphere_acoustic_r`
            // (`star/private/profile_getval.f90:681-682`).
            MesaCellValue::Float(
                prefixes.acoustic_radius[k] / prefixes.photosphere_acoustic_r,
            )
        }

        // `p_L`, `p_lum_*`, `p_log_L*` (`star/private/profile_getval.f90:402-455`).
        "lum_adv" => MesaCellValue::Float(get_ladv(model, k)),
        "lum_plus_lum_adv" => {
            MesaCellValue::Float(model.lum[k] + get_ladv(model, k))
        }
        "lum_rad" => MesaCellValue::Float(get_lrad(model, k) / L_SUN),
        "lum_conv" => MesaCellValue::Float(get_lconv(model, k) / L_SUN),
        "lum_conv_MLT" => {
            MesaCellValue::Float(model.aux.mixing.l_conv[k] / L_SUN)
        }
        "lum_rad_div_L_Edd_sub_fourPrad_div_PchiT" => MesaCellValue::Float(
            crate::io::report::lrad_div_ledd_in_range(model, k)
                - 4.0 * model.prad[k] / (model.peos[k] * model.chi_t[k]),
        ),
        "lum_rad_div_L_Edd" => MesaCellValue::Float(
            crate::io::report::lrad_div_ledd_in_range(model, k),
        ),
        "lum_conv_div_lum_Edd" => {
            let l_rad = get_lrad(model, k);
            let l_edd = get_ledd(model, k);
            MesaCellValue::Float((model.lum[k] - l_rad) / l_edd)
        }
        "lum_conv_div_lum_rad" => {
            let l_rad = get_lrad(model, k);
            MesaCellValue::Float((model.lum[k] - l_rad) / l_rad)
        }
        "lum_rad_div_L" => {
            let l_rad = get_lrad(model, k);
            MesaCellValue::Float(l_rad / f_max_mesa(model.lum[k], 1.0))
        }
        "lum_conv_div_L" => {
            let l_rad = get_lrad(model, k);
            MesaCellValue::Float(
                (model.lum[k] - l_rad) / f_max_mesa(model.lum[k], 1.0),
            )
        }
        "log_Lrad" => {
            MesaCellValue::Float(safe_log10(get_lrad(model, k) / L_SUN))
        }
        "log_Lconv" => MesaCellValue::Float(safe_log10(
            (model.lum[k] - get_lrad(model, k)) / L_SUN,
        )),
        "log_Lconv_div_L" => MesaCellValue::Float(safe_log10(
            (model.lum[k] - get_lrad(model, k)) / model.lum[k],
        )),
        "log_Lrad_div_L" => {
            MesaCellValue::Float(safe_log10(get_lrad(model, k) / model.lum[k]))
        }
        "log_conv_L_div_L" => MesaCellValue::Float(if model.lum[k] > 0.0 {
            safe_log10(get_lconv(model, k) / model.lum[k])
        } else {
            0.0
        }),
        "conv_L_div_L" => MesaCellValue::Float(if model.lum[k] > 0.0 {
            get_lconv(model, k) / model.lum[k]
        } else {
            0.0
        }),
        "r_div_g" => MesaCellValue::Float(model.r[k] / model.grav[k]),
        "g_div_r" => MesaCellValue::Float(model.grav[k] / model.r[k]),
        "eps_nuc_minus_non_nuc_neu" => {
            MesaCellValue::Float(model.eps_nuc[k] - model.non_nuc_neu[k])
        }
        "lum_div_Ledd" => {
            MesaCellValue::Float(model.lum[k] / get_ledd(model, k))
        }
        "log_abs_v" => MesaCellValue::Float(if model.controls.u_flag {
            safe_log10(model.u[k].abs())
        } else if model.controls.v_flag {
            safe_log10(model.v[k].abs())
        } else {
            0.0
        }),
        "superad_reduction_factor" => MesaCellValue::Float(
            model
                .aux
                .mixing
                .superad_reduction_factor
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("superad_reduction_factor", k))?,
        ),
        "gradT_excess_effect" => MesaCellValue::Float(
            model
                .aux
                .mixing
                .gradt_excess_effect
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("gradt_excess_effect", k))?,
        ),
        // `star/private/profile_getval.f90:557-565`: `-99` unless the binary
        // module associated `binary_get_roche_potential`, which it does with
        // `use_tidal_deformation` (`binary/private/run_binary_support.f90:269-
        // 274`).
        "psi_roche" => {
            if model.aux.tidal_deformation.is_some() {
                return Err(StarError::InvalidInput(String::from(
                    "profile column `psi_roche` with tidal_deformation invokes \
                     upstream `roche_psi` \
                     (binary/private/binary_roche_deformation.f90:207, 216-219), \
                     which indexes `b% m(this_star)` using uninitialized \
                     `this_star`/`other_star` locals (deferred upstream bug #1583)",
                )));
            }
            MesaCellValue::Float(-99.0)
        }
        "prad_div_pgas_div_L_div_Ledd" => MesaCellValue::Float(
            (model.prad[k] / model.pgas[k])
                / f_max_mesa(model.lum[k] / get_ledd(model, k), 1.0e-12),
        ),
        "m_div_r" => MesaCellValue::Float(model.m[k] / model.r[k]),
        "dmbar_m_div_r" => {
            MesaCellValue::Float(model.dm_bar[k] * model.m[k] / model.r[k])
        }
        "log_dmbar_m_div_r" => MesaCellValue::Float(safe_log10(
            model.dm_bar[k] * model.m[k] / model.r[k],
        )),
        "log_xr" => {
            MesaCellValue::Float(safe_log10((model.r[0] - model.r[k]) / R_SUN))
        }
        "log_xr_cm" | "log_radial_depth" => {
            MesaCellValue::Float(safe_log10(model.r[0] - model.r[k]))
        }
        "log_xr_div_R" => MesaCellValue::Float(safe_log10(
            (model.r[0] - model.r[k]) / model.r[0],
        )),
        "log_column_depth" => MesaCellValue::Float(safe_log10(
            model.xmstar * prefixes.dq_prefix[k]
                / (FOUR_PI * model.r[k] * model.r[k]),
        )),
        "dRstar_div_dr" => {
            let rp1 = if k + 1 < nz {
                model.r[k + 1]
            } else {
                model.r_center
            };
            MesaCellValue::Float(
                (model.r[0] - model.r_center) / (model.r[k] - rp1),
            )
        }
        "dr_div_R" => MesaCellValue::Float(dr / model.r[0]),
        "log_dr_div_R" => MesaCellValue::Float(safe_log10(dr / model.r[0])),
        "dr_div_rmid" => MesaCellValue::Float(dr / model.rmid[k]),
        "log_dr_div_rmid" => {
            MesaCellValue::Float(safe_log10(dr / model.rmid[k]))
        }
        "cell_internal_energy_fraction" | "cell_ie_div_star_ie" => {
            MesaCellValue::Float(
                model.energy[k] * model.dm[k]
                    / model.aux.step_hist.total_internal_energy_end,
            )
        }
        // `energy_start(k)*dm(k)/total_internal_energy_start`, the phase-2
        // integral from `save_start_values` (`profile_getval.f90:696-697`,
        // `star/private/struct_burn_mix.f90:348-354`).
        "cell_internal_energy_fraction_start" => MesaCellValue::Float(
            model.energy_start[k] * model.dm[k]
                / model.aux.total_energy_integrals_start.ok_or_else(|| {
                    not_set(name, "total_internal_energy_start")
                })?[0],
        ),
        "log_rel_E_err" => {
            // `s% total_energy_start` (`profile_getval.f90:686-687`), set by
            // `save_start_values` (`star/private/struct_burn_mix.f90:348-354`).
            let e_start = model
                .aux
                .total_energy_integrals_start
                .ok_or_else(|| not_set(name, "total_energy_start"))?[5];
            let err_k = model
                .aux
                .ergs_error
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("ergs_error", k))?;
            MesaCellValue::Float(safe_log10((err_k / e_start).abs()))
        }
        "ergs_error_integral" => {
            MesaCellValue::Float(prefixes.ergs_error_prefix[k])
        }
        "ergs_rel_error_integral" => {
            let e_end = model.aux.step_hist.total_energy_end;
            MesaCellValue::Float(if e_end == 0.0 {
                0.0
            } else {
                prefixes.ergs_error_prefix[k] / e_end
            })
        }
        "t_rad" => MesaCellValue::Float(
            1.0 / (CLIGHT * model.opacity[k] * model.rho[k]),
        ),
        "log_t_rad" => MesaCellValue::Float(spyres_math::log10(
            1.0 / (CLIGHT * model.opacity[k] * model.rho[k]),
        )),
        "dr_div_cs_yr" => MesaCellValue::Float(dr / model.csound[k] / SECYER),
        "log_dr_div_cs_yr" => {
            MesaCellValue::Float(safe_log10(dr / model.csound[k] / SECYER))
        }
        // `p_cell_collapse_time` (`star/private/profile_getval.f90:785-797`);
        // `p_log_cell_collapse_time` (`:799-810`) is the same value passed
        // through `safe_log10`.
        "cell_collapse_time" | "log_cell_collapse_time" => {
            let mut val = 0.0;
            if model.controls.v_flag {
                let (rp1, vp1) = if k + 1 == nz {
                    (model.r_center, model.v_center)
                } else {
                    (model.r[k + 1], model.v[k + 1])
                };
                if vp1 > model.v[k] {
                    val = (model.r[k] - rp1) / (vp1 - model.v[k]);
                }
            }
            if name == "log_cell_collapse_time" {
                val = safe_log10(val);
            }
            MesaCellValue::Float(val)
        }
        "compression_gradient" => {
            let val = if nz < 2 {
                0.0
            } else if k == 0 {
                model.aux.rho_start[0]
                    * ((1.0 / model.rho[0] - 1.0 / model.aux.rho_start[0])
                        - (1.0 / model.rho[1] - 1.0 / model.aux.rho_start[1]))
            } else {
                model.aux.rho_start[k - 1]
                    * ((1.0 / model.rho[k - 1]
                        - 1.0 / model.aux.rho_start[k - 1])
                        - (1.0 / model.rho[k] - 1.0 / model.aux.rho_start[k]))
            };
            MesaCellValue::Float(val)
        }
        "tau_eff" => MesaCellValue::Float(tau_eff(model, k)),
        "tau_eff_div_tau" => {
            MesaCellValue::Float(tau_eff(model, k) / model.tau[k])
        }
        "extra_opacity_factor" => {
            MesaCellValue::Float(extra_opacity_factor(model))
        }
        "log_kap_times_factor" => MesaCellValue::Float(safe_log10(
            model.opacity[k] * extra_opacity_factor(model),
        )),
        // `s% kap_frac_op_mono(k)` (`profile_getval.f90:854-855`), stored by
        // `get_kap` (`star/private/kap_support.f90:258, 315, 450`).
        "kap_frac_op_mono" => MesaCellValue::Float(
            model
                .aux
                .kap_frac_op_mono
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("kap_frac_op_mono", k))?,
        ),
        "logT_face_div_logT_bb" => {
            let num = if k == 0 {
                safe_log10(model.teff)
            } else {
                (model.dq[k - 1] * model.ln_t[k]
                    + model.dq[k] * model.ln_t[k - 1])
                    / (model.dq[k - 1] + model.dq[k])
                    / LN10
            };
            let den = safe_log10(spyres_math::pow(
                model.lum[k]
                    / (FOUR_PI * model.r[k] * model.r[k] * BOLTZ_SIGMA),
                0.25,
            ));
            MesaCellValue::Float(num / den)
        }
        "thermal_time_to_surface" => {
            MesaCellValue::Float(if model.lum[0] > 0.0 {
                prefixes.thermal_time_num_prefix[k] / model.lum[0]
            } else {
                0.0
            })
        }
        "log_thermal_time_to_surface" => {
            MesaCellValue::Float(if model.lum[0] > 0.0 {
                safe_log10(prefixes.thermal_time_num_prefix[k] / model.lum[0])
            } else {
                0.0
            })
        }
        "log_CpT" => MesaCellValue::Float(safe_log10(model.cp[k] * model.t[k])),
        "log_CpT_absMdot_div_L" => MesaCellValue::Float(safe_log10(
            model.cp[k] * model.t[k] * model.mstar_dot.abs()
                / f_max_mesa(model.lum[k], 1.0e-99),
        )),
        "rho_times_r3" => MesaCellValue::Float(
            get_rho_face_val(model, k) * model.r[k] * model.r[k] * model.r[k],
        ),
        "log_rho_times_r3" => MesaCellValue::Float(safe_log10(
            get_rho_face_val(model, k) * model.r[k] * model.r[k] * model.r[k],
        )),
        "v_times_t_div_r" => MesaCellValue::Float(if model.controls.u_flag {
            model.aux.u_face_ad[k].val * model.time_sec / model.r[k]
        } else if model.controls.v_flag {
            model.v[k] * model.time_sec / model.r[k]
        } else {
            0.0
        }),
        "log_c_div_tau" => {
            MesaCellValue::Float(safe_log10(CLIGHT / model.tau[k]))
        }
        "log_v_escape" => MesaCellValue::Float(safe_log10(
            (2.0 * model.cgrav[k] * model.m[k] / model.r[k]).sqrt(),
        )),
        "log_J_div_M53" => {
            MesaCellValue::Float(if model.controls.rotation_flag {
                safe_log10(
                    prefixes.j_rot_dm_suffix[k] * 1.0e-50
                        / spyres_math::pow(model.m[k] / M_SUN, 5.0 / 3.0),
                )
            } else {
                -99.0
            })
        }
        "shear" => MesaCellValue::Float(if_rot(
            model,
            &model.aux.rotmix.omega_shear,
            k,
            0.0,
        )?),
        "log_abs_shear" => {
            MesaCellValue::Float(if model.controls.rotation_flag {
                safe_log10(
                    model
                        .aux
                        .rotmix
                        .omega_shear
                        .get(k)
                        .copied()
                        .ok_or_else(|| unset_at("omega_shear", k))?,
                )
            } else {
                -99.0
            })
        }
        "log_abs_dlnR_domega" => {
            MesaCellValue::Float(if model.controls.rotation_flag {
                -safe_log10(
                    model
                        .aux
                        .rotmix
                        .omega_shear
                        .get(k)
                        .copied()
                        .ok_or_else(|| unset_at("omega_shear", k))?,
                )
            } else {
                -99.0
            })
        }
        "ft_rot_div_fp_rot" => {
            MesaCellValue::Float(if model.controls.rotation_flag {
                model.aux.ft_rot[k] / model.aux.fp_rot[k]
            } else {
                1.0
            })
        }
        "w_div_w_crit_roche" | "w_div_w_crit_roche2" => {
            MesaCellValue::Float(if_rot(model, &model.aux.w_div_wc, k, 0.0)?)
        }
        "log_am_nu_rot" | "am_log_nu_rot" => MesaCellValue::Float(safe_log10(
            if_rot(model, &model.aux.am_nu_rot, k, 0.0)?,
        )),
        "log_am_nu_non_rot" | "am_log_nu_non_rot" => MesaCellValue::Float(
            safe_log10(if_rot(model, &model.aux.am_nu_non_rot, k, 0.0)?),
        ),
        "eps_phase_separation" => MesaCellValue::Float(
            if model.controls.do_phase_separation
                && model.controls.do_phase_separation_heating
            {
                model.aux.eps_phase_separation[k]
            } else {
                0.0
            },
        ),
        "eps_WD_sedimentation" => {
            MesaCellValue::Float(if model.controls.do_element_diffusion {
                model.aux.eps_wd_sedimentation[k]
            } else {
                0.0
            })
        }
        "log_eps_WD_sedimentation" => {
            MesaCellValue::Float(if model.controls.do_element_diffusion {
                safe_log10(model.aux.eps_wd_sedimentation[k])
            } else {
                0.0
            })
        }
        "eps_diffusion" => {
            MesaCellValue::Float(if model.controls.do_element_diffusion {
                model.aux.eps_diffusion[k]
            } else {
                0.0
            })
        }
        "log_eps_diffusion" => {
            MesaCellValue::Float(if model.controls.do_element_diffusion {
                safe_log10(model.aux.eps_diffusion[k])
            } else {
                0.0
            })
        }
        "e_field" => {
            MesaCellValue::Float(if model.controls.do_element_diffusion {
                model
                    .aux
                    .e_field
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("e_field", k))?
            } else {
                0.0
            })
        }
        "log_e_field" => {
            MesaCellValue::Float(if model.controls.do_element_diffusion {
                safe_log10(
                    model
                        .aux
                        .e_field
                        .get(k)
                        .copied()
                        .ok_or_else(|| unset_at("e_field", k))?,
                )
            } else {
                0.0
            })
        }
        "g_field_element_diffusion" => {
            MesaCellValue::Float(if model.controls.do_element_diffusion {
                model
                    .aux
                    .g_field_element_diffusion
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("g_field_element_diffusion", k))?
            } else {
                0.0
            })
        }
        "log_g_field_element_diffusion" => {
            MesaCellValue::Float(if model.controls.do_element_diffusion {
                safe_log10(
                    model
                        .aux
                        .g_field_element_diffusion
                        .get(k)
                        .copied()
                        .ok_or_else(|| {
                            unset_at("g_field_element_diffusion", k)
                        })?,
                )
            } else {
                0.0
            })
        }
        "eE_div_mg_element_diffusion" => {
            MesaCellValue::Float(if model.controls.do_element_diffusion {
                let gf = model
                    .aux
                    .g_field_element_diffusion
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("g_field_element_diffusion", k))?;
                if gf == 0.0 {
                    0.0
                } else {
                    let ef = model
                        .aux
                        .e_field
                        .get(k)
                        .copied()
                        .ok_or_else(|| unset_at("e_field", k))?;
                    QE * ef / (AMU * gf)
                }
            } else {
                0.0
            })
        }
        "log_eE_div_mg_element_diffusion" => {
            MesaCellValue::Float(if model.controls.do_element_diffusion {
                let ef = model
                    .aux
                    .e_field
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("e_field", k))?;
                let gf = model
                    .aux
                    .g_field_element_diffusion
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("g_field_element_diffusion", k))?;
                safe_log10(QE * ef / (AMU * gf))
            } else {
                0.0
            })
        }
        "richardson_number" => MesaCellValue::Float(if_rot(
            model,
            &model.aux.rotmix.richardson_number,
            k,
            0.0,
        )?),
        "am_domega_dlnR" => MesaCellValue::Float(if_rot(
            model,
            &model.aux.rotmix.domega_dlnr,
            k,
            0.0,
        )?),
        "am_log_sig" | "am_log_sig_omega" => MesaCellValue::Float(safe_log10(
            if_rot(model, &model.aux.am_sig_omega, k, 0.0)?,
        )),
        "am_log_sig_j" => MesaCellValue::Float(safe_log10(if_rot(
            model,
            &model.aux.am_sig_j,
            k,
            0.0,
        )?)),
        "am_log_nu_omega" => MesaCellValue::Float(safe_log10(if_rot(
            model,
            &model.aux.am_nu_omega,
            k,
            0.0,
        )?)),
        "am_log_nu_j" => MesaCellValue::Float(safe_log10(if_rot(
            model,
            &model.aux.am_nu_j,
            k,
            0.0,
        )?)),
        "am_log_D_visc" | "am_log_D_DSI" | "am_log_D_SH" | "am_log_D_SSI"
        | "am_log_D_ES" | "am_log_D_GSF" | "am_log_D_ST" | "am_log_nu_ST" => {
            let mw = &model.controls.mix_wind;
            let rm = &model.aux.rotmix;
            let (am_f, d_f, arr): (f64, f64, &[f64]) = match name {
                "am_log_D_visc" => {
                    (mw.am_nu_visc_factor, mw.d_visc_factor, &rm.d_visc)
                }
                "am_log_D_DSI" => {
                    (mw.am_nu_dsi_factor, mw.d_dsi_factor, &rm.d_dsi)
                }
                "am_log_D_SH" => (mw.am_nu_sh_factor, mw.d_sh_factor, &rm.d_sh),
                "am_log_D_SSI" => {
                    (mw.am_nu_ssi_factor, mw.d_ssi_factor, &rm.d_ssi)
                }
                "am_log_D_ES" => (mw.am_nu_es_factor, mw.d_es_factor, &rm.d_es),
                "am_log_D_GSF" => {
                    (mw.am_nu_gsf_factor, mw.d_gsf_factor, &rm.d_gsf)
                }
                "am_log_D_ST" => (mw.am_nu_st_factor, mw.d_st_factor, &rm.d_st),
                _ => (mw.am_nu_st_factor, mw.d_st_factor, &rm.nu_st),
            };
            let f = if am_f >= 0.0 { am_f } else { d_f };
            let nu_fac = am_nu_factor_at(model, k);
            MesaCellValue::Float(safe_log10(
                nu_fac * f * if_rot(model, arr, k, 0.0)?,
            ))
        }
        "dynamo_log_B_r" => MesaCellValue::Float(safe_log10(if_rot(
            model,
            &model.aux.rotmix.dynamo_b_r,
            k,
            0.0,
        )?)),
        "dynamo_log_B_phi" => MesaCellValue::Float(safe_log10(if_rot(
            model,
            &model.aux.rotmix.dynamo_b_phi,
            k,
            0.0,
        )?)),
        "grada_face" => MesaCellValue::Float(model.aux.mixing.grada_face[k]),
        "gradr_div_grada" => MesaCellValue::Float(
            model.gradr[k] / model.aux.mixing.grada_face[k],
        ),
        "QQ" => MesaCellValue::Float(if model.controls.rsp_flag {
            model
                .aux
                .rsp
                .qq_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("qq_rsp", k))?
        } else {
            model
                .aux
                .qq
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("qq", k))?
        }),
        // `s% phase(k) = res(i_phase)` (`star/private/micro.f90:485`).
        "eos_phase" => MesaCellValue::Float(model.eos_res[k][I_PHASE]),
        "latent_ddlnT" => MesaCellValue::Float(
            model
                .aux
                .latent_ddlnt
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("latent_ddlnt", k))?,
        ),
        "latent_ddlnRho" => MesaCellValue::Float(
            model
                .aux
                .latent_ddlnrho
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("latent_ddlnrho", k))?,
        ),
        "chiRho_for_partials" => {
            MesaCellValue::Float(chi_rho_for_partials(model, k))
        }
        "chiT_for_partials" => {
            MesaCellValue::Float(chi_t_for_partials(model, k))
        }
        "rel_diff_chiRho_for_partials" => MesaCellValue::Float(
            (chi_rho_for_partials(model, k) - model.chi_rho[k])
                / model.chi_rho[k],
        ),
        "rel_diff_chiT_for_partials" => MesaCellValue::Float(
            (chi_t_for_partials(model, k) - model.chi_t[k]) / model.chi_t[k],
        ),
        "dkap_dlnrho_face" => MesaCellValue::Float(
            interp_val_to_pt_slices(
                &model.d_opacity_dlnd[..nz],
                k + 1,
                nz,
                &model.dq[..nz],
            )
            .map_err(|e| face_interp_failed(name, &e))?,
        ),
        "dkap_dlnT_face" => MesaCellValue::Float(
            interp_val_to_pt_slices(
                &model.d_opacity_dlnt[..nz],
                k + 1,
                nz,
                &model.dq[..nz],
            )
            .map_err(|e| face_interp_failed(name, &e))?,
        ),
        "eps_nuc_start" => MesaCellValue::Float(
            model
                .eps_nuc_start
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("eps_nuc_start", k))?,
        ),
        "signed_log_eps_nuc" => {
            MesaCellValue::Float(signed_log(model.eps_nuc[k]))
        }
        "d_epsnuc_dlnd" => MesaCellValue::Float(model.d_epsnuc_dlnd[k]),
        "d_epsnuc_dlnT" => MesaCellValue::Float(model.d_epsnuc_dlnt[k]),
        "d_lnepsnuc_dlnd" => MesaCellValue::Float(
            model.d_epsnuc_dlnd[k] / f_max_mesa(model.eps_nuc[k].abs(), 1.0),
        ),
        "d_lnepsnuc_dlnT" => MesaCellValue::Float(
            model.d_epsnuc_dlnt[k] / f_max_mesa(model.eps_nuc[k].abs(), 1.0),
        ),
        "deps_dlnd_face" => MesaCellValue::Float(
            interp_val_to_pt_slices(
                &model.d_epsnuc_dlnd[..nz],
                k + 1,
                nz,
                &model.dq[..nz],
            )
            .map_err(|e| face_interp_failed(name, &e))?,
        ),
        "deps_dlnT_face" => MesaCellValue::Float(
            interp_val_to_pt_slices(
                &model.d_epsnuc_dlnt[..nz],
                k + 1,
                nz,
                &model.dq[..nz],
            )
            .map_err(|e| face_interp_failed(name, &e))?,
        ),
        "log_irradiation_heat" => MesaCellValue::Float(safe_log10(
            model
                .aux
                .irradiation_heat
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("irradiation_heat", k))?,
        )),
        "extra_L" => {
            MesaCellValue::Float(prefixes.extra_heat_dm_suffix[k] / L_SUN)
        }
        "log_extra_L" => MesaCellValue::Float(safe_log10(
            prefixes.extra_heat_dm_suffix[k] / L_SUN,
        )),
        "extra_jdot" => MesaCellValue::Float(
            model
                .aux
                .extra_jdot
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("extra_jdot", k))?,
        ),
        "extra_omegadot" => MesaCellValue::Float(
            model
                .aux
                .extra_omegadot
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("extra_omegadot", k))?,
        ),
        "extra_grav" => MesaCellValue::Float(
            model
                .aux
                .extra_grav
                .get(k)
                .map(|a| a.val)
                .ok_or_else(|| unset_at("extra_grav", k))?,
        ),
        "alpha_mlt" => MesaCellValue::Float(
            model
                .aux
                .mixing
                .alpha_mlt
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("alpha_mlt", k))?,
        ),
        "div_v" => MesaCellValue::Float(if model.controls.v_flag {
            let (vp1, ap1) = if k + 1 == nz {
                (model.v_center, FOUR_PI * model.r_center * model.r_center)
            } else {
                (model.v[k + 1], FOUR_PI * model.r[k + 1] * model.r[k + 1])
            };
            (FOUR_PI * model.r[k] * model.r[k] * model.v[k] - ap1 * vp1)
                * model.rho[k]
                / model.dm[k]
        } else {
            0.0
        }),
        "d_v_div_r_dm" | "d_v_div_r_dr" => {
            let mut val = 0.0;
            if model.controls.v_flag {
                let (vp1, rp1) = if k + 1 == nz {
                    (model.v_center, model.r_center)
                } else {
                    (model.v[k + 1], model.r[k + 1])
                };
                if rp1 > 0.0 {
                    let diff_dm =
                        (model.v[k] / model.r[k] - vp1 / rp1) / model.dm[k];
                    val = if name == "d_v_div_r_dr" {
                        FOUR_PI
                            * model.rmid[k]
                            * model.rmid[k]
                            * model.rho[k]
                            * diff_dm
                    } else {
                        diff_dm
                    };
                }
            }
            MesaCellValue::Float(val)
        }
        "dvdt_grav" => MesaCellValue::Float(
            -model.cgrav[k] * model.m[k] / (model.r[k] * model.r[k]),
        ),
        "grav_eff" => {
            if !model.controls.v_flag
                && !model.controls.mix_wind.zero_when_allocate
            {
                return Err(StarError::InvalidInput(String::from(
                    "profile:grav_eff reads uninitialized s% dxh_v when \
                     v_flag = .false. and zero_when_allocate = .false. \
                     (star/private/alloc.f90:600,1754; deferred bug #2061)",
                )));
            }
            if model.controls.v_flag {
                let fp_int =
                    (if_rot(model, &model.aux.fp_rot, k, 1.0)? as i64) as f64;
                let g_eff = fp_int * model.cgrav[k] * model.m[k]
                    / (model.r[k] * model.r[k]);
                let dxh_v = model
                    .aux
                    .dxh_v
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("dxh_v", k))?;
                MesaCellValue::Float(dxh_v / model.dt / g_eff)
            } else {
                MesaCellValue::Float(0.0)
            }
        }
        "dvdt_dPdm" => MesaCellValue::Float(if k > 0 {
            -FOUR_PI
                * model.r[k]
                * model.r[k]
                * (model.peos[k - 1] - model.peos[k])
                / model.dm_bar[k]
        } else {
            0.0
        }),
        "du" => MesaCellValue::Float(if model.controls.u_flag {
            if k + 1 == nz {
                model.u[k]
            } else {
                model.u[k] - model.u[k + 1]
            }
        } else {
            0.0
        }),
        "P_face" => MesaCellValue::Float(if model.controls.u_flag {
            model.aux.p_face_ad[k].val
        } else {
            0.0
        }),
        "log_P_face" => MesaCellValue::Float(if model.controls.u_flag {
            safe_log10(model.aux.p_face_ad[k].val)
        } else {
            0.0
        }),
        "dlnP_dlnR" => MesaCellValue::Float(if k > 0 {
            spyres_math::log(
                model.aux.p_face_ad[k - 1].val / model.aux.p_face_ad[k].val,
            ) / (model.ln_r[k - 1] - model.ln_r[k])
        } else {
            0.0
        }),
        "dlnRho_dlnR" => MesaCellValue::Float(if k > 0 {
            spyres_math::log(
                get_rho_face_val(model, k - 1) / get_rho_face_val(model, k),
            ) / (model.ln_r[k - 1] - model.ln_r[k])
        } else {
            0.0
        }),
        "gradP_div_rho" => MesaCellValue::Float(if k > 0 {
            FOUR_PI
                * model.r[k]
                * model.r[k]
                * (model.peos[k - 1] - model.peos[k])
                / model.dm_bar[k]
        } else {
            0.0
        }),
        "dPdr_div_grav" => MesaCellValue::Float(
            if k > 0
                && k + 1 < nz
                && model.cgrav[k] > 0.0
                && model.controls.rti_flag
            {
                model.aux.dpdr_info[k] / get_rho_face_val(model, k)
            } else {
                0.0
            },
        ),
        "log_abs_eps_grav_dm_div_L" => MesaCellValue::Float(safe_log10(
            model.eps_grav_ad[k].val.abs() * model.dm[k]
                / f_max_mesa(model.lum[k].abs(), 1.0),
        )),
        "eps_grav_composition_term" => MesaCellValue::Float(
            if model.controls.include_composition_in_eps_grav {
                model
                    .aux
                    .eps_grav_composition_term
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("eps_grav_composition_term", k))?
            } else {
                0.0
            },
        ),
        "log_xm_div_delta_m" => {
            let dm_step = (model.dt * model.mstar_dot).abs();
            MesaCellValue::Float(if dm_step > 0.0 {
                safe_log10((model.m[0] - model.m[k]) / dm_step)
            } else {
                0.0
            })
        }
        "xm_div_delta_m" => {
            let dm_step = (model.dt * model.mstar_dot).abs();
            MesaCellValue::Float(if dm_step > 0.0 {
                (model.m[0] - model.m[k]) / dm_step
            } else {
                0.0
            })
        }
        "env_eps_grav" => MesaCellValue::Float(
            -model.aux.mixing.gradt_sub_grada[k]
                * model.grav[k]
                * model.mstar_dot
                * model.cp[k]
                * model.t[k]
                / (FOUR_PI * model.r[k] * model.r[k] * model.peos[k]),
        ),
        "mlt_Zeta" => {
            let dg = model.gradr[k] - model.aux.mixing.grada_face[k];
            MesaCellValue::Float(if dg.abs() > 1.0e-20 {
                (model.gradr[k] - model.gradt[k]) / dg
            } else {
                0.0
            })
        }
        "mlt_Gamma" => MesaCellValue::Float(model.mlt_gamma[k]),
        "mlt_Pturb" => {
            let mut val = 0.0;
            if model.controls.mlt_pturb_factor > 0.0
                && model.aux.okay_to_set_mlt_vc
                && model
                    .aux
                    .mlt_vc_old
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("mlt_vc_old", k))?
                    > 0.0
            {
                val = model.controls.mlt_pturb_factor
                    * spyres_math::pow2(model.mlt_vc[k])
                    * get_rho_face_val(model, k)
                    / 3.0;
            }
            MesaCellValue::Float(val)
        }
        "gradT_sub_a" => MesaCellValue::Float(
            model.gradt[k] - model.aux.mixing.grada_face[k],
        ),
        "gradT_rel_err" => MesaCellValue::Float(if k > 0 {
            let v = (model.ln_t[k - 1] - model.ln_t[k])
                / (model.ln_peos[k - 1] - model.ln_peos[k]);
            (model.gradt[k] - v) / model.gradt[k]
        } else {
            0.0
        }),
        "gradr_sub_gradT" => {
            MesaCellValue::Float(model.gradr[k] - model.gradt[k])
        }
        "gradT_sub_gradr" => {
            MesaCellValue::Float(model.gradt[k] - model.gradr[k])
        }
        "gradT_div_gradr" => {
            MesaCellValue::Float(if model.gradr[k].abs() < 1.0e-99 {
                1.0
            } else {
                model.gradt[k] / model.gradr[k]
            })
        }
        "log_gradT_div_gradr" => {
            MesaCellValue::Float(if model.gradr[k].abs() < 1.0e-99 {
                0.0
            } else {
                safe_log10(model.gradt[k] / model.gradr[k])
            })
        }
        "mlt_vc" => MesaCellValue::Float(model.mlt_vc[k]),
        "log_mlt_vc" => MesaCellValue::Float(safe_log10(model.mlt_vc[k])),
        "conv_vel_div_mlt_vc" => {
            MesaCellValue::Float(if model.mlt_vc[k] > 0.0 {
                model.conv_vel[k] / model.mlt_vc[k]
            } else {
                0.0
            })
        }
        "mlt_D" => MesaCellValue::Float(model.mlt_d[k]),
        "mlt_gradT" => MesaCellValue::Float(model.aux.mixing.mlt_gradt[k]),
        "mlt_Y_face" => MesaCellValue::Float(model.aux.mixing.y_face[k]),
        "mlt_log_abs_Y" => {
            MesaCellValue::Float(safe_log10(model.aux.mixing.y_face[k].abs()))
        }
        "tdc_num_iters" => MesaCellValue::Int(i64::from(
            model
                .aux
                .mixing
                .tdc_num_iters
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("tdc_num_iters", k))?,
        )),
        "dvc_dt_TDC_div_g" => MesaCellValue::Float(
            model
                .aux
                .mixing
                .dvc_dt_tdc
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("dvc_dt_TDC", k))?
                / model.grav[k],
        ),
        "delta_r" => MesaCellValue::Float(model.r[k] - model.aux.r_start[k]),
        "delta_L" => MesaCellValue::Float(model.lum[k] - model.lum_start[k]),
        "delta_cell_vol" => {
            let (rp1, rp1_start) = if k + 1 == nz {
                (model.r_center, model.r_center_old)
            } else {
                (model.r[k + 1], model.aux.r_start[k + 1])
            };
            let r00 = model.r[k];
            let r00_start = model.aux.r_start[k];
            let dr3 = r00 * r00 * r00 - rp1 * rp1 * rp1;
            let dr3_start = r00_start * r00_start * r00_start
                - rp1_start * rp1_start * rp1_start;
            MesaCellValue::Float(FOUR_THIRDS_PI * (dr3 - dr3_start))
        }
        "delta_entropy" => MesaCellValue::Float(
            model.entropy[k]
                - spyres_math::exp(model.ln_s_start[k]) / (AVO * KERG),
        ),
        "delta_T" => MesaCellValue::Float(
            model.t[k] - spyres_math::exp(model.ln_t_start[k]),
        ),
        "delta_rho" => MesaCellValue::Float(
            model.rho[k] - spyres_math::exp(model.lnd_start[k]),
        ),
        "delta_eps_nuc" => {
            MesaCellValue::Float(model.eps_nuc[k] - model.eps_nuc_start[k])
        }
        "delta_mu" => MesaCellValue::Float(
            model.mu[k]
                - model
                    .mu_start
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("mu_start", k))?,
        ),
        "log_D_leftover" => MesaCellValue::Float(
            if model.mixing_type[k] == MixingType::LeftoverConvectiveMixing {
                safe_log10(d_non_rot()?)
            } else {
                -99.0
            },
        ),
        "log_D_anon" => MesaCellValue::Float(
            if model.mixing_type[k] == MixingType::AnonymousMixing {
                safe_log10(d_non_rot()?)
            } else {
                -99.0
            },
        ),
        "log_D_mix_non_rotation" => {
            MesaCellValue::Float(safe_log10(d_non_rot()?))
        }
        "log_D_mix_rotation" => {
            MesaCellValue::Float(safe_log10(model.d_mix[k] - d_non_rot()?))
        }
        "log_D_omega" => {
            MesaCellValue::Float(if model.controls.rotation_flag {
                safe_log10(model.aux.rotmix.d_omega[k])
            } else {
                0.0
            })
        }
        "source_plus_alpha_RTI" => {
            MesaCellValue::Float(if model.controls.rti_flag {
                model.aux.source_plus_alpha_rti[k]
            } else {
                0.0
            })
        }
        "source_minus_alpha_RTI" => {
            MesaCellValue::Float(if model.controls.rti_flag {
                model.aux.source_minus_alpha_rti[k]
            } else {
                0.0
            })
        }
        "log_source_RTI" => MesaCellValue::Float(if model.controls.rti_flag {
            safe_log10(model.aux.source_plus_alpha_rti[k])
        } else {
            0.0
        }),
        "log_etamid_RTI" => MesaCellValue::Float(if model.controls.rti_flag {
            safe_log10(model.aux.etamid_rti[k])
        } else {
            0.0
        }),
        "log_sigmid_RTI" => MesaCellValue::Float(if model.controls.rti_flag {
            safe_log10(model.aux.sigmid_rti[k])
        } else {
            0.0
        }),
        "log_sig_raw_mix" => {
            MesaCellValue::Float(safe_log10(model.aux.mixing.sig_raw[k]))
        }
        "burn_avg_epsnuc" => {
            MesaCellValue::Float(if model.controls.op_split_burn {
                model.aux.burn_avg_epsnuc[k]
            } else {
                0.0
            })
        }
        "log_burn_avg_epsnuc" => {
            MesaCellValue::Float(if model.controls.op_split_burn {
                safe_log10(model.aux.burn_avg_epsnuc[k].abs())
            } else {
                0.0
            })
        }
        "burn_num_iters" => {
            MesaCellValue::Int(if model.controls.op_split_burn {
                model
                    .aux
                    .burn_num_iters
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("burn_num_iters", k))?
                    as i64
            } else {
                0
            })
        }
        "dt_times_conv_vel_div_mixing_length" => MesaCellValue::Float(
            model.dt * model.conv_vel[k]
                / model.aux.mixing.mlt_mixing_length[k],
        ),
        "log_dt_times_conv_vel_div_mixing_length" => {
            MesaCellValue::Float(safe_log10(
                model.dt * model.conv_vel[k]
                    / model.aux.mixing.mlt_mixing_length[k],
            ))
        }
        "conv_vel_div_L_vel" => MesaCellValue::Float(
            model.conv_vel[k] / f_max_mesa(1.0, get_l_vel(model, k + 1)?),
        ),
        "log_cp_T_div_t_sound" => {
            let t_sound = model.peos[k]
                / (model.rho[k] * model.grav[k])
                / model.csound[k];
            MesaCellValue::Float(safe_log10(model.cp[k] * model.t[k] / t_sound))
        }
        "log_t_thermal" => MesaCellValue::Float(safe_log10(
            model.cp[k] * model.t[k] * (model.m[0] - model.m[k]) / model.lum[k],
        )),
        "log_t_sound" => MesaCellValue::Float(safe_log10(
            model.peos[k] / (model.rho[k] * model.grav[k]) / model.csound[k],
        )),
        "cno_div_z" => {
            // `s% xa(s% net_iso(i), k)` for c12, n14, o16, h1 and he4
            // (`profile_getval.f90:1738-1746`); with one of them missing
            // from the net, upstream reads `xa(0, k)`, outside the array.
            let xa = model.cell_xa(k);
            let x_slot = |s: Option<usize>| {
                s.map(|j| xa[j]).ok_or_else(|| {
                    StarError::InvalidInput(String::from(
                        "profile column `cno_div_z` needs c12, n14, o16, h1 \
                         and he4 in the net: upstream reads s% xa(0,k) \
                         outside the array otherwise \
                         (star/private/profile_getval.f90:1739-1741, #169)",
                    ))
                })
            };
            let cno = x_slot(prefixes.cno_slots[0])?
                + x_slot(prefixes.cno_slots[1])?
                + x_slot(prefixes.cno_slots[2])?;
            let z = 1.0
                - (x_slot(prefixes.h_he_slots[0])?
                    + x_slot(prefixes.h_he_slots[1])?);
            MesaCellValue::Float(if z > 1.0e-50 { cno / z } else { 0.0 })
        }
        "dE" => MesaCellValue::Float(model.energy[k] - model.energy_start[k]),
        "dv" => MesaCellValue::Float(if !model.controls.v_flag {
            0.0
        } else if k + 1 < nz {
            model.v[k + 1] - model.v[k]
        } else {
            -model.v[k]
        }),
        "dr_ratio" => MesaCellValue::Float(if k == 0 || k + 1 == nz {
            1.0
        } else {
            (model.r[k - 1] - model.r[k]) / (model.r[k] - model.r[k + 1])
        }),
        "dt_dv_div_dr" => MesaCellValue::Float(if !model.controls.v_flag {
            0.0
        } else if k + 1 < nz {
            model.dt * (model.v[k + 1] - model.v[k])
                / (model.r[k] - model.r[k + 1])
        } else {
            -model.dt * model.v[k] / model.r[k]
        }),
        "dlog_h1_dlogP" | "dlog_he3_dlogP" | "dlog_he4_dlogP"
        | "dlog_c12_dlogP" | "dlog_c13_dlogP" | "dlog_n14_dlogP"
        | "dlog_o16_dlogP" | "dlog_ne20_dlogP" | "dlog_mg24_dlogP"
        | "dlog_si28_dlogP" => {
            let iso = &name[5..name.len() - 6];
            let cid = NuclideCatalog::builtin_ref()
                .get_nuclide_index(iso)
                .ok_or_else(|| not_set(name, "chem_id"))?;
            MesaCellValue::Float(get_dlogx_dlogp(model, cid, k + 1)?)
        }
        "dlog_pp_dlogP" | "dlog_cno_dlogP" | "dlog_3alf_dlogP"
        | "dlog_burn_c_dlogP" | "dlog_burn_n_dlogP" | "dlog_burn_o_dlogP"
        | "dlog_burn_ne_dlogP" | "dlog_burn_na_dlogP"
        | "dlog_burn_mg_dlogP" | "dlog_cc_dlogP" | "dlog_co_dlogP"
        | "dlog_oo_dlogP" | "dlog_burn_si_dlogP" | "dlog_burn_s_dlogP"
        | "dlog_burn_ar_dlogP" | "dlog_burn_ca_dlogP"
        | "dlog_burn_ti_dlogP" | "dlog_burn_cr_dlogP"
        | "dlog_burn_fe_dlogP" | "dlog_pnhe4_dlogP" | "dlog_photo_dlogP"
        | "dlog_other_dlogP" => {
            // `get_dlog_eps_dlogP(<category>, k)` with the category of each
            // column (`star/private/profile_getval.f90:1799-1840`), named as
            // `chem/public/chem_def.f90:2607-2635` names it.
            let cat_key = match &name[5..name.len() - 6] {
                "3alf" => "tri_alpha",
                "burn_c" => "c_alpha",
                "burn_n" => "n_alpha",
                "burn_o" => "o_alpha",
                "burn_ne" => "ne_alpha",
                "burn_na" => "na_alpha",
                "burn_mg" => "mg_alpha",
                "burn_si" => "si_alpha",
                "burn_s" => "s_alpha",
                "burn_ar" => "ar_alpha",
                "burn_ca" => "ca_alpha",
                "burn_ti" => "ti_alpha",
                "burn_cr" => "cr_alpha",
                "burn_fe" => "fe_co_ni",
                "cc" => "c12_c12",
                "co" => "c12_o16",
                "oo" => "o16_o16",
                other => other,
            };
            let cat_id = spyres_chem::category_id(cat_key);
            MesaCellValue::Float(get_dlog_eps_dlogp(model, cat_id, k + 1)?)
        }
        "total_energy_sign" => {
            // `star/private/profile_getval.f90:2024-2034`.
            let e = cell_section_total_energy(model, k);
            MesaCellValue::Int(if e > 0.0 {
                1
            } else if e < 0.0 {
                -1
            } else {
                0
            })
        }
        // `s% dwork_dm(k) = dwork_dm_ad%val` (`star/private/
        // hydro_energy.f90:96`).
        "dwork_dm" => MesaCellValue::Float(
            model
                .aux
                .dwork_dm
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("dwork_dm", k))?,
        ),
        "Ptrb" => MesaCellValue::Float(if model.controls.rsp2_flag {
            get_etrb(model, k) * model.rho[k]
        } else if model.controls.rsp_flag {
            model
                .aux
                .rsp
                .et_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("et_rsp", k))?
                * model.rho[k]
        } else {
            0.0
        }),
        "log_Ptrb" => MesaCellValue::Float(if model.controls.rsp2_flag {
            safe_log10(get_etrb(model, k) * model.rho[k])
        } else if model.controls.rsp_flag {
            safe_log10(
                model
                    .aux
                    .rsp
                    .et_rsp
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("et_rsp", k))?
                    * model.rho[k],
            )
        } else {
            0.0
        }),
        // `star/private/profile_getval.f90:1867-1882`. With RSP the column
        // is `s% RSP_w(k)`. SPYRES keeps `w` only in the solver work array
        // and holds `RSP_Et = w*w` beside it (`rsp/hyd.rs`
        // `apply_corrections`, `star/private/rsp_step.f90:1045-1052`;
        // `hydro_vars.f90:739` sets `RSP_w = sqrt(RSP_Et)`). Since `w >= 0`
        // and `sqrt(w*w)` rounds back to `w` exactly in binary64, `sqrt` of
        // the stored `RSP_Et` is `RSP_w` bit for bit.
        "w" => MesaCellValue::Float(if model.controls.rsp2_flag {
            get_w(model, k)
        } else if model.controls.rsp_flag {
            model.aux.rsp.et_rsp[k].sqrt()
        } else {
            model.mlt_vc[k] / SQRT_2_DIV_3
        }),
        "log_w" => {
            MesaCellValue::Float(safe_log10(if model.controls.rsp2_flag {
                get_w(model, k)
            } else if model.controls.rsp_flag {
                model.aux.rsp.et_rsp[k].sqrt()
            } else {
                model.mlt_vc[k] / SQRT_2_DIV_3
            }))
        }
        "etrb" => MesaCellValue::Float(if model.controls.rsp2_flag {
            get_etrb(model, k)
        } else if model.controls.rsp_flag {
            model
                .aux
                .rsp
                .et_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("et_rsp", k))?
        } else {
            0.0
        }),
        "log_etrb" => MesaCellValue::Float(if model.controls.rsp2_flag {
            safe_log10(get_etrb(model, k))
        } else if model.controls.rsp_flag {
            safe_log10(
                model
                    .aux
                    .rsp
                    .et_rsp
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("et_rsp", k))?,
            )
        } else {
            0.0
        }),
        "Pvsc" => MesaCellValue::Float(
            if model.controls.use_pvsc_art_visc || model.controls.rsp_flag {
                model
                    .aux
                    .rsp
                    .pvsc_rsp
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("pvsc_rsp", k))?
            } else {
                0.0
            },
        ),
        "Hp_face" => MesaCellValue::Float(
            if model.controls.rsp_flag || model.controls.rsp2_flag {
                model
                    .aux
                    .rsp
                    .hp_face
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("hp_face", k))?
            } else {
                0.0
            },
        ),
        "Y_face" => MesaCellValue::Float(
            if model.controls.rsp_flag || model.controls.rsp2_flag {
                model
                    .aux
                    .rsp
                    .y_face_rsp
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("y_face_rsp", k))?
            } else {
                0.0
            },
        ),
        "PII_face" => MesaCellValue::Float(
            if model.controls.rsp_flag || model.controls.rsp2_flag {
                model
                    .aux
                    .rsp
                    .pii_rsp
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("pii_rsp", k))?
            } else {
                0.0
            },
        ),
        "Chi" => MesaCellValue::Float(
            model
                .aux
                .rsp
                .chi_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("chi_rsp", k))?,
        ),
        "COUPL" => MesaCellValue::Float(
            model
                .aux
                .rsp
                .coupl_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("coupl_rsp", k))?,
        ),
        "SOURCE" => MesaCellValue::Float(
            model
                .aux
                .rsp
                .source_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("source_rsp", k))?,
        ),
        "DAMP" => MesaCellValue::Float(
            model
                .aux
                .rsp
                .damp_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("damp_rsp", k))?,
        ),
        "DAMPR" => MesaCellValue::Float(
            model
                .aux
                .rsp
                .dampr_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("dampr_rsp", k))?,
        ),
        "Eq" => MesaCellValue::Float(
            model
                .aux
                .rsp
                .eq_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("eq_rsp", k))?,
        ),
        "Uq" => MesaCellValue::Float(
            model
                .aux
                .rsp
                .uq_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("uq_rsp", k))?,
        ),
        "Lr" => MesaCellValue::Float(get_lrad(model, k)),
        "Lr_div_L" => MesaCellValue::Float(get_lrad(model, k) / model.lum[k]),
        "Lc" => MesaCellValue::Float(get_lconv(model, k)),
        "Lc_div_L" => MesaCellValue::Float(get_lconv(model, k) / model.lum[k]),
        "Lt" => MesaCellValue::Float(
            if model.controls.rsp_flag || model.controls.rsp2_flag {
                model
                    .aux
                    .rsp
                    .lt_rsp
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("lt_rsp", k))?
            } else {
                0.0
            },
        ),
        "Lt_div_L" => MesaCellValue::Float(
            if model.controls.rsp_flag || model.controls.rsp2_flag {
                model
                    .aux
                    .rsp
                    .lt_rsp
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("lt_rsp", k))?
                    / model.lum[k]
            } else {
                0.0
            },
        ),
        "rsp_logEt" => MesaCellValue::Float(if model.controls.rsp_flag {
            safe_log10(
                model
                    .aux
                    .rsp
                    .et_rsp
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("et_rsp", k))?,
            )
        } else {
            0.0
        }),
        "rsp_erad" => MesaCellValue::Float(if model.controls.rsp_flag {
            model
                .aux
                .rsp
                .erad_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("erad_rsp", k))?
        } else {
            0.0
        }),
        "rsp_log_erad" => MesaCellValue::Float(if model.controls.rsp_flag {
            safe_log10(
                model
                    .aux
                    .rsp
                    .erad_rsp
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("erad_rsp", k))?,
            )
        } else {
            0.0
        }),
        "rsp_Lr" => MesaCellValue::Float(if model.controls.rsp_flag {
            model
                .aux
                .rsp
                .fr_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("fr_rsp", k))?
                * FOUR_PI
                * model.r[k]
                * model.r[k]
        } else {
            0.0
        }),
        "rsp_Lc" => {
            let idx = if k == 0 && nz > 1 { 1 } else { k };
            MesaCellValue::Float(if model.controls.rsp_flag {
                model
                    .aux
                    .rsp
                    .lc_rsp
                    .get(idx)
                    .copied()
                    .ok_or_else(|| unset_at("lc_rsp", idx))?
            } else {
                0.0
            })
        }
        "rsp_Lt" => {
            let idx = if k == 0 && nz > 1 { 1 } else { k };
            MesaCellValue::Float(if model.controls.rsp_flag {
                model
                    .aux
                    .rsp
                    .lt_rsp
                    .get(idx)
                    .copied()
                    .ok_or_else(|| unset_at("lt_rsp", idx))?
            } else {
                0.0
            })
        }
        "rsp_src" => MesaCellValue::Float(if model.controls.rsp_flag {
            model
                .aux
                .rsp
                .source_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("source_rsp", k))?
        } else {
            0.0
        }),
        "rsp_sink" => MesaCellValue::Float(if model.controls.rsp_flag {
            model
                .aux
                .rsp
                .damp_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("damp_rsp", k))?
                + model
                    .aux
                    .rsp
                    .dampr_rsp
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("dampr_rsp", k))?
        } else {
            0.0
        }),
        "rsp_damp" => MesaCellValue::Float(if model.controls.rsp_flag {
            model
                .aux
                .rsp
                .damp_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("damp_rsp", k))?
        } else {
            0.0
        }),
        "rsp_dampR" => MesaCellValue::Float(if model.controls.rsp_flag {
            model
                .aux
                .rsp
                .dampr_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("dampr_rsp", k))?
        } else {
            0.0
        }),
        "rsp_Chi" => MesaCellValue::Float(if model.controls.rsp_flag {
            model
                .aux
                .rsp
                .chi_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("chi_rsp", k))?
        } else {
            0.0
        }),
        "rsp_heat_exchange_timescale" => {
            MesaCellValue::Float(if model.controls.rsp_flag {
                1.0 / (CLIGHT * model.opacity[k] * model.rho[k])
            } else {
                0.0
            })
        }
        "rsp_log_dt_div_heat_exchange_timescale" => {
            MesaCellValue::Float(if model.controls.rsp_flag {
                safe_log10(model.dt * CLIGHT * model.opacity[k] * model.rho[k])
            } else {
                0.0
            })
        }
        "rsp_log_heat_exchange_timescale" => {
            MesaCellValue::Float(if model.controls.rsp_flag {
                safe_log10(1.0 / (CLIGHT * model.opacity[k] * model.rho[k]))
            } else {
                0.0
            })
        }
        "rsp_gradT" => MesaCellValue::Float(if model.controls.rsp_flag {
            if k > 0 {
                model
                    .aux
                    .rsp
                    .y_face_rsp
                    .get(k)
                    .copied()
                    .ok_or_else(|| unset_at("y_face_rsp", k))?
                    + 0.5 * (model.grada[k - 1] + model.grada[k])
            } else if nz > 1 {
                model
                    .aux
                    .rsp
                    .y_face_rsp
                    .get(1)
                    .copied()
                    .ok_or_else(|| unset_at("y_face_rsp", 1))?
                    + 0.5 * (model.grada[0] + model.grada[1])
            } else {
                0.0
            }
        } else {
            0.0
        }),
        "d_u_div_rmid" => {
            MesaCellValue::Float(if model.controls.u_flag && k > 0 {
                model.u[k - 1] / model.rmid[k - 1] - model.u[k] / model.rmid[k]
            } else {
                0.0
            })
        }
        "d_u_div_rmid_start" => {
            MesaCellValue::Float(if model.controls.u_flag && k > 0 {
                model.u[k - 1] / model.aux.rmid_start[k - 1]
                    - model.u[k] / model.aux.rmid_start[k]
            } else {
                0.0
            })
        }
        "log_cell_specific_IE" => {
            MesaCellValue::Float(safe_log10(model.energy[k]))
        }
        "log_cell_ie_div_star_ie" => MesaCellValue::Float(safe_log10(
            model.energy[k] * model.dm[k]
                / model.aux.step_hist.total_internal_energy_end,
        )),
        "cell_specific_PE" => MesaCellValue::Float(cell_specific_pe(model, k)),
        "cell_specific_KE" => MesaCellValue::Float(cell_specific_ke(model, k)),
        "cell_IE_div_IE_plus_KE" => MesaCellValue::Float(
            model.energy[k] / (model.energy[k] + cell_specific_ke(model, k)),
        ),
        "cell_KE_div_IE_plus_KE" => {
            let ke = cell_specific_ke(model, k);
            MesaCellValue::Float(ke / (model.energy[k] + ke))
        }
        "log_L_div_CpTMdot" => {
            let star_mdot = model.mstar_dot / (M_SUN / SECYER);
            MesaCellValue::Float(if star_mdot == 0.0 {
                0.0
            } else {
                safe_log10(
                    model.lum[k]
                        / (model.cp[k]
                            * model.t[k]
                            * star_mdot.abs()
                            * (M_SUN / SECYER)),
                )
            })
        }
        "log_mdot_cs" => MesaCellValue::Float(safe_log10(
            FOUR_PI * model.r[k] * model.r[k] * model.csound[k] * model.rho[k]
                / (M_SUN / SECYER),
        )),
        "log_mdot_v" => MesaCellValue::Float(if model.controls.u_flag {
            safe_log10(
                FOUR_PI
                    * model.r[k]
                    * model.r[k]
                    * model.aux.u_face_ad[k].val
                    * model.rho[k]
                    / (M_SUN / SECYER),
            )
        } else if model.controls.v_flag {
            safe_log10(
                FOUR_PI * model.r[k] * model.r[k] * model.v[k] * model.rho[k]
                    / (M_SUN / SECYER),
            )
        } else {
            0.0
        }),
        "grad_density" => MesaCellValue::Float(
            model
                .aux
                .rotmix
                .grad_density
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("grad_density", k))?,
        ),
        "grad_temperature" => MesaCellValue::Float(
            model
                .aux
                .rotmix
                .grad_temperature
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("grad_temperature", k))?,
        ),
        "grada_sub_gradr" => MesaCellValue::Float(
            model.aux.mixing.grada_face[k] - model.gradr[k],
        ),
        "gradL_sub_gradr" => {
            MesaCellValue::Float(model.gradl[k] - model.gradr[k])
        }
        "sch_stable" => {
            MesaCellValue::Float(if model.grada[k] > model.gradr[k] {
                1.0
            } else {
                0.0
            })
        }
        "ledoux_stable" => {
            MesaCellValue::Float(if model.gradl[k] > model.gradr[k] {
                1.0
            } else {
                0.0
            })
        }
        "dominant_isoA_for_thermohaline" => {
            let cid = model
                .aux
                .mixing
                .dominant_iso_for_thermohaline
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("dominant_iso_for_thermohaline", k))?;
            let a = NuclideCatalog::builtin_ref()
                .get_by_id(cid)
                .ok_or_else(|| unset_at("dominant_iso_for_thermohaline", k))?
                .z_plus_n as i64;
            MesaCellValue::Int(a)
        }
        "dominant_isoZ_for_thermohaline" => {
            let cid = model
                .aux
                .mixing
                .dominant_iso_for_thermohaline
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("dominant_iso_for_thermohaline", k))?;
            let z = NuclideCatalog::builtin_ref()
                .get_by_id(cid)
                .ok_or_else(|| unset_at("dominant_iso_for_thermohaline", k))?
                .z as i64;
            MesaCellValue::Int(z)
        }
        "gradL_composition_term" => MesaCellValue::Float(
            model
                .aux
                .mixing
                .gradl_composition_term
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("gradl_composition_term", k))?,
        ),
        "log_brunt_B" => MesaCellValue::Float(spyres_math::log10(f_max_mesa(
            model.brunt_b[k],
            1.0e-99,
        ))),
        "brunt_nonB" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                -model.aux.mixing.gradt_sub_grada[k]
            } else {
                0.0
            })
        }
        "log_brunt_nonB" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                spyres_math::log10(f_max_mesa(
                    -model.aux.mixing.gradt_sub_grada[k],
                    1.0e-99,
                ))
            } else {
                0.0
            })
        }
        "log_brunt_N2_composition_term" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                safe_log10(model.aux.brunt_n2_composition_term[k])
            } else {
                0.0
            })
        }
        "log_brunt_N2_structure_term" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                safe_log10(
                    model.brunt_n2[k] - model.aux.brunt_n2_composition_term[k],
                )
            } else {
                0.0
            })
        }
        "brunt_A_div_x2" => {
            let x = model.r[k] / model.r[0];
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                model.brunt_n2[k] * model.r[k] / model.grav[k] / x / x
            } else {
                0.0
            })
        }
        "log_brunt_N2_dimensionless" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                let omega_dyn2 = 3.0 * model.cgrav[0] * model.m_grav[0]
                    / spyres_math::pow3(model.r[0]);
                safe_log10(model.brunt_n2[k] / omega_dyn2)
            } else {
                0.0
            })
        }
        "log_brunt_N" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                safe_log10(f_max_mesa(0.0, model.brunt_n2[k]).sqrt())
            } else {
                0.0
            })
        }
        "log_brunt_N2" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                safe_log10(model.brunt_n2[k])
            } else {
                0.0
            })
        }
        "brunt_nu" => {
            let n2 = if model.controls.calculate_brunt_n2 {
                model.brunt_n2[k]
            } else {
                0.0
            };
            MesaCellValue::Float((1.0e6 / TWO_PI) * f_max_mesa(n2, 0.0).sqrt())
        }
        "lamb_Sl1" | "lamb_Sl2" | "lamb_Sl3" | "lamb_Sl10" => {
            let l_factor = match name {
                "lamb_Sl1" => 2.0_f64,
                "lamb_Sl2" => 6.0_f64,
                "lamb_Sl3" => 12.0_f64,
                _ => 110.0_f64,
            };
            MesaCellValue::Float(
                (1.0e6 / TWO_PI) * l_factor.sqrt() * cs_f / model.r[k],
            )
        }
        "brunt_N_div_r_integral" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                get_brunt_n_div_r_integral(model, k + 1)?
            } else {
                0.0
            })
        }
        "brunt_N2_sub_omega2" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                let d = model.brunt_n2[k]
                    - spyres_math::pow2(TWO_PI * prefixes.nu_max / 1.0e6);
                if d > 0.0 {
                    1.0
                } else {
                    0.0
                }
            } else {
                0.0
            })
        }
        "sl2_sub_omega2" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                let d = 2.0 * spyres_math::pow2(cs_f / model.r[k])
                    - spyres_math::pow2(TWO_PI * prefixes.nu_max / 1.0e6);
                if d >= 0.0 {
                    1.0
                } else {
                    0.0
                }
            } else {
                0.0
            })
        }
        "k_r_integral" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                get_k_r_integral(model, k + 1, 1, prefixes.nu_max, 1.0)?
            } else {
                0.0
            })
        }
        "logR_kap" => MesaCellValue::Float(
            model.lnd[k] / LN10 - 3.0 * model.ln_t[k] / LN10 + 18.0,
        ),
        "logW" => MesaCellValue::Float(
            model.ln_pgas[k] / LN10 - 4.0 * model.ln_t[k] / LN10,
        ),
        "logV" => MesaCellValue::Float(
            model.lnd[k] / LN10 - 0.7 * model.ln_e[k] / LN10 + 20.0,
        ),
        "dlnX_dr" => {
            let klo = k.saturating_sub(1);
            let khi = (k + 1).min(nz - 1);
            let ratio = f_max_mesa(
                f_max_mesa(model.xh_mass[klo], 1.0e-99)
                    / f_max_mesa(model.xh_mass[khi], 1.0e-99),
                1.0e-99,
            );
            MesaCellValue::Float(
                spyres_math::log(ratio) / (model.rmid[klo] - model.rmid[khi]),
            )
        }
        "dlnY_dr" => {
            let klo = k.saturating_sub(1);
            let khi = (k + 1).min(nz - 1);
            let ratio = f_max_mesa(
                f_max_mesa(model.yhe_mass[klo], 1.0e-99)
                    / f_max_mesa(model.yhe_mass[khi], 1.0e-99),
                1.0e-99,
            );
            MesaCellValue::Float(
                spyres_math::log(ratio) / (model.rmid[klo] - model.rmid[khi]),
            )
        }
        "dlnRho_dr" => {
            let klo = k.saturating_sub(1);
            let khi = (k + 1).min(nz - 1);
            MesaCellValue::Float(
                (model.lnd[klo] - model.lnd[khi])
                    / (model.rmid[klo] - model.rmid[khi]),
            )
        }
        "zFe" | "log_zFe" => {
            let cat = NuclideCatalog::builtin_ref();
            let xa = model.cell_xa(k);
            let mut sum = 0.0;
            for (j, &cid) in model.chem_id.iter().enumerate() {
                if cat.get_by_id(cid).is_some_and(|n| n.z >= 24) {
                    sum += xa[j];
                }
            }
            MesaCellValue::Float(if name == "log_zFe" {
                safe_log10(sum)
            } else {
                sum
            })
        }
        // `s% max_abs_xa_corr(k)` is stored by `sizequ` on each solver
        // iteration (`star/private/solver_support.f90:398-502`).
        "max_abs_xa_corr" => MesaCellValue::Float(
            model
                .aux
                .max_abs_xa_corr
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("max_abs_xa_corr", k))?,
        ),
        "tau_conv" => MesaCellValue::Float(
            crate::io::report::eval_conv_time_scale_zone(model, k),
        ),
        "dt_div_tau_conv" => MesaCellValue::Float(
            model.dt
                / f_max_mesa(
                    1.0e-20,
                    crate::io::report::eval_conv_time_scale_zone(model, k),
                ),
        ),
        "log_dt_div_tau_conv" => MesaCellValue::Float(safe_log10(
            model.dt
                / f_max_mesa(
                    1.0e-20,
                    crate::io::report::eval_conv_time_scale_zone(model, k),
                ),
        )),
        "tau_qhse" => MesaCellValue::Float(qhse_time_scale(model, k)),
        "tau_epsnuc" => MesaCellValue::Float(eps_nuc_time_scale(model, k)),
        "tau_cool" => MesaCellValue::Float(cooling_time_scale(model, k)),
        // Stored flux-limiter vectors (`star/private/profile_getval.f90:776-784`).
        "flux_limit_R" => {
            if model.controls.use_dprad_dm_form_of_t_gradient_eqn && k > 0 {
                MesaCellValue::Float(
                    model
                        .aux
                        .flux_limit_r
                        .get(k)
                        .copied()
                        .ok_or_else(|| unset_at("flux_limit_R", k))?,
                )
            } else {
                MesaCellValue::Float(0.0)
            }
        }
        "flux_limit_lambda" => {
            if model.controls.use_dprad_dm_form_of_t_gradient_eqn && k > 0 {
                MesaCellValue::Float(
                    model
                        .aux
                        .flux_limit_lambda
                        .get(k)
                        .copied()
                        .ok_or_else(|| unset_at("flux_limit_lambda", k))?,
                )
            } else {
                MesaCellValue::Float(1.0)
            }
        }

        // `p_rsp_*` scalar columns (`star/private/profile_getval.f90:1924-2020`).
        "rsp_Hp_face" => MesaCellValue::Float(if model.controls.rsp_flag {
            model
                .aux
                .rsp
                .hp_face
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("hp_face", k))?
        } else {
            0.0
        }),
        "rsp_Y_face" => {
            let idx = if k == 0 && nz > 1 { 1 } else { k };
            MesaCellValue::Float(if model.controls.rsp_flag {
                model
                    .aux
                    .rsp
                    .y_face_rsp
                    .get(idx)
                    .copied()
                    .ok_or_else(|| unset_at("y_face_rsp", idx))?
            } else {
                0.0
            })
        }
        "rsp_Lc_div_L" => {
            let idx = if k == 0 && nz > 1 { 1 } else { k };
            MesaCellValue::Float(if model.controls.rsp_flag {
                model
                    .aux
                    .rsp
                    .lc_rsp
                    .get(idx)
                    .copied()
                    .ok_or_else(|| unset_at("lc_rsp", idx))?
                    / model.lum[idx]
            } else {
                0.0
            })
        }
        "rsp_Lr_div_L" => MesaCellValue::Float(if model.controls.rsp_flag {
            model
                .aux
                .rsp
                .fr_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("fr_rsp", k))?
                * FOUR_PI
                * model.r[k]
                * model.r[k]
                / model.lum[k]
        } else {
            0.0
        }),
        "rsp_Lt_div_L" => {
            let idx = if k == 0 && nz > 1 { 1 } else { k };
            MesaCellValue::Float(if model.controls.rsp_flag {
                model
                    .aux
                    .rsp
                    .lt_rsp
                    .get(idx)
                    .copied()
                    .ok_or_else(|| unset_at("lt_rsp", idx))?
                    / model.lum[idx]
            } else {
                0.0
            })
        }
        "rsp_Et" => MesaCellValue::Float(if model.controls.rsp_flag {
            model
                .aux
                .rsp
                .et_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("et_rsp", k))?
        } else {
            0.0
        }),
        "rsp_Pt" => MesaCellValue::Float(if model.controls.rsp_flag {
            model
                .aux
                .rsp
                .ptrb_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("ptrb_rsp", k))?
        } else {
            0.0
        }),
        "rsp_Eq" => MesaCellValue::Float(if model.controls.rsp_flag {
            model
                .aux
                .rsp
                .eq_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("eq_rsp", k))?
        } else {
            0.0
        }),
        "rsp_src_snk" => MesaCellValue::Float(if model.controls.rsp_flag {
            model
                .aux
                .rsp
                .coupl_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("coupl_rsp", k))?
        } else {
            0.0
        }),
        "rsp_Uq" => {
            let idx = if k == 0 && nz > 1 { 1 } else { k };
            MesaCellValue::Float(if model.controls.rsp_flag {
                model
                    .aux
                    .rsp
                    .uq_rsp
                    .get(idx)
                    .copied()
                    .ok_or_else(|| unset_at("uq_rsp", idx))?
            } else {
                0.0
            })
        }
        "rsp_Pvsc" => MesaCellValue::Float(if model.controls.rsp_flag {
            model
                .aux
                .rsp
                .pvsc_rsp
                .get(k)
                .copied()
                .ok_or_else(|| unset_at("pvsc_rsp", k))?
        } else {
            0.0
        }),
        // `star/private/profile_getval.f90:2246-2250`: an id with no case
        // stops the run.
        other => {
            return Err(StarError::InvalidInput(format!(
                "FATAL ERROR in profile_getval: no evaluation for profile \
                 column {other:?} (star/private/profile_getval.f90:2246-2250)"
            )));
        }
    };
    Ok(val)
}

pub(super) fn species_mass_msun(model: &StarModel, iso_name: &str) -> f64 {
    let Some(j) = resolve_iso_slot(model, iso_name).ok().and_then(|(_, s)| s)
    else {
        return 0.0;
    };
    let mut sum = 0.0;
    for k in 0..model.nz {
        sum += model.dm[k] * model.cell_xa(k)[j];
    }
    sum / M_SUN
}
