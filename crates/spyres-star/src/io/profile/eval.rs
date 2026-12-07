// SPDX-License-Identifier: GPL-3.0-or-later
//! Radial `profileN.data` scalar evaluation (`star/private/profile_getval.f90`).

use spyres_const::{
    MixingType, BOLTZ_SIGMA, FOUR_PI, LN10, L_SUN, M_SUN, R_SUN, SECDAY, TWO_PI,
};
use spyres_eos::{
    I_DE_DRHO, I_FRAC_CMS, I_FRAC_FREE_EOS, I_FRAC_HELM, I_FRAC_IDEAL,
    I_FRAC_OPAL_SCVH, I_FRAC_PC, I_FRAC_SKYE,
};

use super::columns::ProfileColumnSpec;
use crate::io::history::MesaCellValue;
use crate::io::report::{
    csound_face_at, equatorial_and_polar_r_cm, eval_astero_report_scalars,
    eval_cell_entropy_kerg, eval_upstream_omega_crit, get_ledd,
    get_lrad_div_ledd, resolve_iso_slot, safe_log10, StepReportContext,
};
use crate::mesh::eps_mdot::eval_cell_specific_total_energy;
use crate::state::model::StarModel;

/// Signed base-10 logarithm `sign(1d0, val) * log10(max(1d0, abs(val)))`
/// (`star/private/profile_getval.f90:468, 476, 480, 483`).
#[inline]
fn signed_log(val: f64) -> f64 {
    let sgn = if val.is_sign_negative() { -1.0 } else { 1.0 };
    sgn * spyres_math::log10(val.abs().max(1.0))
}

pub(crate) struct ProfilePrefixCache {
    dm_prefix: Vec<f64>,
    dq_prefix: Vec<f64>,
    acoustic_depth: Vec<f64>,
    acoustic_radius: Vec<f64>,
    photosphere_acoustic_r: f64,
}

impl ProfilePrefixCache {
    pub(crate) fn build(
        model: &StarModel,
        ctx: &StepReportContext,
        specs: &[ProfileColumnSpec],
    ) -> Self {
        let nz = model.nz;
        let mut need_dm = false;
        let mut need_dq = false;
        let mut need_ac = false;
        let mut need_phot_ac_r = false;
        for sp in specs {
            if let ProfileColumnSpec::Scalar(n) = sp {
                match *n {
                    "xm" | "logxm" => need_dm = true,
                    "xq" | "logxq" => need_dq = true,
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
        let (acoustic_depth, acoustic_radius) = if need_ac {
            let dr_cs: Vec<f64> = (0..nz)
                .map(|j| {
                    let dr = if j + 1 == nz {
                        model.r[j] - model.r_center
                    } else {
                        model.r[j] - model.r[j + 1]
                    };
                    dr / model.csound[j].max(1.0e-99)
                })
                .collect();
            let mut ad = Vec::with_capacity(nz);
            let mut acc_d = 0.0;
            for &x in &dr_cs {
                ad.push(acc_d);
                acc_d += x;
            }
            let mut ar = vec![0.0; nz];
            let mut acc_r = 0.0;
            for j in (0..nz).rev() {
                acc_r += dr_cs[j];
                ar[j] = acc_r;
            }
            (ad, ar)
        } else {
            (Vec::new(), Vec::new())
        };
        let photosphere_acoustic_r = if need_phot_ac_r {
            eval_astero_report_scalars(model, &ctx.phot).0
        } else {
            0.0
        };
        Self {
            dm_prefix,
            dq_prefix,
            acoustic_depth,
            acoustic_radius,
            photosphere_acoustic_r,
        }
    }
}

#[allow(clippy::too_many_lines)]
pub(crate) fn eval_profile_scalar(
    name: &'static str,
    model: &StarModel,
    ctx: &StepReportContext,
    prefixes: &ProfilePrefixCache,
    k: usize,
) -> MesaCellValue {
    let nz = model.nz;
    let r_surf = model.r[0].max(1.0e-99);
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
    let d_non_rot = ctx.d_mix_non_rotation.get(k).copied().unwrap_or(0.0);

    match name {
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
                .unwrap_or(MixingType::NoMixing)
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
            MesaCellValue::Float(model.m_grav[k] / model.m[k].max(1.0e-99))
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
            model.dq[k - 1] / model.dq[k].max(1.0e-99)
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
                    - spyres_math::log(spyres_math::f_max_mesa(
                        model.r_center,
                        1.0,
                    ))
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
            safe_log10(spyres_math::exp(model.ln_t_surf_ad.val))
        } else {
            (model.dq[k - 1] * model.ln_t[k] + model.dq[k] * model.ln_t[k - 1])
                / (model.dq[k - 1] + model.dq[k]).max(1.0e-99)
                / LN10
        }),
        "logT_bb" => MesaCellValue::Float(safe_log10(spyres_math::pow(
            model.lum[k].max(0.0)
                / (FOUR_PI * model.r[k] * model.r[k] * BOLTZ_SIGMA)
                    .max(1.0e-99),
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
            MesaCellValue::Float(model.pgas[k] / model.peos[k].max(1.0e-99))
        }
        "prad_div_pgas" => {
            MesaCellValue::Float(model.prad[k] / model.pgas[k].max(1.0e-99))
        }

        "energy" => MesaCellValue::Float(model.energy[k]),
        "logE" => MesaCellValue::Float(model.ln_e[k] / LN10),
        "entropy" => MesaCellValue::Float(eval_cell_entropy_kerg(model, k)),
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
        "dr_div_cs" => MesaCellValue::Float(dr / model.csound[k].max(1.0e-99)),
        "log_dr_div_cs" => {
            MesaCellValue::Float(safe_log10(dr / model.csound[k].max(1.0e-99)))
        }
        "dt_cs_div_dr" => {
            MesaCellValue::Float(model.dt * model.csound[k] / dr.max(1.0e-99))
        }
        "log_dt_cs_div_dr" => MesaCellValue::Float(safe_log10(
            model.dt * model.csound[k] / dr.max(1.0e-99),
        )),

        "x" | "x_mass_fraction_H" => MesaCellValue::Float(model.xh_mass[k]),
        "log_x" => MesaCellValue::Float(safe_log10(model.xh_mass[k])),
        "y" | "y_mass_fraction_He" => MesaCellValue::Float(model.yhe_mass[k]),
        "log_y" => MesaCellValue::Float(safe_log10(model.yhe_mass[k])),
        "z" | "z_mass_fraction_metals" => MesaCellValue::Float(model.z_mass[k]),
        "log_z" => MesaCellValue::Float(safe_log10(model.z_mass[k])),

        "luminosity" => MesaCellValue::Float(model.lum[k] / L_SUN),
        // `p_logL` in `star/private/profile_getval.f90:485-486`: `safe_log10(max(1d-12, s% L(k)/Lsun))`.
        "logL" => MesaCellValue::Float(safe_log10(
            (model.lum[k] / L_SUN).max(1.0e-12),
        )),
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
            model.aux.nonnucneu_channels.get(k).map_or(0.0, |c| c[0]),
        ),
        "nonnucneu_brem" => MesaCellValue::Float(
            model.aux.nonnucneu_channels.get(k).map_or(0.0, |c| c[1]),
        ),
        "nonnucneu_phot" => MesaCellValue::Float(
            model.aux.nonnucneu_channels.get(k).map_or(0.0, |c| c[2]),
        ),
        "nonnucneu_pair" => MesaCellValue::Float(
            model.aux.nonnucneu_channels.get(k).map_or(0.0, |c| c[3]),
        ),
        "nonnucneu_reco" => MesaCellValue::Float(
            model.aux.nonnucneu_channels.get(k).map_or(0.0, |c| c[4]),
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
            model.aux.ergs_error.get(k).copied().unwrap_or(0.0),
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
            model.aux.kap_frac.get(k).map_or(0.0, |f| f[0]),
        ),
        "kap_frac_highT" => MesaCellValue::Float(
            model.aux.kap_frac.get(k).map_or(0.0, |f| f[1]),
        ),
        "kap_frac_Type2" => MesaCellValue::Float(
            model.aux.kap_frac.get(k).map_or(0.0, |f| f[2]),
        ),
        "kap_frac_Compton" => MesaCellValue::Float(
            model.aux.kap_frac.get(k).map_or(0.0, |f| f[3]),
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
        "logtau" => MesaCellValue::Float(safe_log10(model.tau[k])),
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
                .unwrap_or(0.0),
        ),
        "conv_vel" => MesaCellValue::Float(model.conv_vel[k]),
        "log_conv_vel" => MesaCellValue::Float(safe_log10(model.conv_vel[k])),
        "conv_vel_div_csound" => {
            MesaCellValue::Float(model.conv_vel[k] / cs_f.max(1.0e-99))
        }
        "log_D_mix" => MesaCellValue::Float(safe_log10(model.d_mix[k])),
        "log_mlt_D_mix" => MesaCellValue::Float(safe_log10(model.mlt_d[k])),
        "log_mlt_Gamma" => MesaCellValue::Float(safe_log10(model.mlt_gamma[k])),
        "log_sig_mix" => MesaCellValue::Float(safe_log10(model.sig[k])),
        // `p_log_D_{conv,semi,ovr,thrm}` use `D_mix_non_rotation(k)` (`profile_getval.f90:1263-1299`).
        "log_D_conv" => MesaCellValue::Float(
            if model.mixing_type[k] == MixingType::ConvectiveMixing {
                safe_log10(d_non_rot)
            } else {
                -99.0
            },
        ),
        "log_D_semi" => MesaCellValue::Float(
            if model.mixing_type[k] == MixingType::SemiconvectiveMixing {
                safe_log10(d_non_rot)
            } else {
                -99.0
            },
        ),
        "log_D_ovr" => MesaCellValue::Float(
            if model.mixing_type[k] == MixingType::OvershootMixing {
                safe_log10(d_non_rot)
            } else {
                -99.0
            },
        ),
        "log_D_thrm" => MesaCellValue::Float(
            if model.mixing_type[k] == MixingType::ThermohalineMixing {
                safe_log10(d_non_rot)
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
                model.brunt_n2[k] * model.r[k] / model.grav[k].max(1.0e-99)
            } else {
                0.0
            })
        }
        "brunt_N2_dimensionless" | "brunt_N_dimensionless" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                let omega_dyn2 = (3.0 * model.cgrav[0] * model.m_grav[0]
                    / spyres_math::pow3(model.r[0].max(1.0e-99)))
                .max(1.0e-99);
                if name == "brunt_N2_dimensionless" {
                    model.brunt_n2[k] / omega_dyn2
                } else {
                    (model.brunt_n2[k].max(0.0) / omega_dyn2).sqrt()
                }
            } else {
                0.0
            })
        }
        "brunt_N" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                // MESA 26.4.1 object __profile_getval_MOD_getval_for_profile+0x17e7: operand order per `maxsd`/`minsd` (#1301).
                spyres_math::f_max_mesa(0.0, model.brunt_n2[k]).sqrt()
            } else {
                0.0
            })
        }
        "brunt_frequency" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                // MESA 26.4.1 object __profile_getval_MOD_getval_for_profile+0x1a49: operand order per `maxsd`/`minsd` (#1301).
                (SECDAY / TWO_PI)
                    * spyres_math::f_max_mesa(0.0, model.brunt_n2[k]).sqrt()
            } else {
                0.0
            })
        }
        "log_brunt_nu" => {
            MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                // MESA 26.4.1 object __profile_getval_MOD_getval_for_profile+0x17e7: operand order per `maxsd`/`minsd` (#1301).
                safe_log10(
                    (1.0e6 / TWO_PI)
                        * spyres_math::f_max_mesa(0.0, model.brunt_n2[k])
                            .sqrt(),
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
        "lamb_S" => MesaCellValue::Float(
            2.0_f64.sqrt() * cs_f / model.r[k].max(1.0e-99),
        ),
        "lamb_S2" => {
            let s = 2.0_f64.sqrt() * cs_f / model.r[k].max(1.0e-99);
            MesaCellValue::Float(s * s)
        }
        "log_lamb_Sl1" | "log_lamb_Sl2" | "log_lamb_Sl3" | "log_lamb_Sl10" => {
            let l_factor = match name {
                "log_lamb_Sl1" => 2.0_f64,
                "log_lamb_Sl2" => 6.0_f64,
                "log_lamb_Sl3" => 12.0_f64,
                _ => 110.0_f64,
            };
            let nu_lamb_uhz = (1.0e6 / TWO_PI) * l_factor.sqrt() * cs_f
                / model.r[k].max(1.0e-99);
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
        "v_div_csound" | "v_div_cs" => {
            MesaCellValue::Float(v_k / cs_f.max(1.0e-99))
        }
        "v_div_r" => {
            let vf = if model.controls.u_flag {
                model.aux.u_face_ad[k].val
            } else if model.controls.v_flag {
                model.v[k]
            } else {
                0.0
            };
            MesaCellValue::Float(vf / model.r[k].max(1.0e-99))
        }
        // `p_v_div_vesc` (`u(k)`) vs `p_v_div_v_escape` (`u_face_ad(k)%val`) (`profile_getval.f90:967-980`).
        "v_div_vesc" => {
            let vesc = (2.0 * model.cgrav[k] * model.m[k]
                / model.r[k].max(1.0e-99))
            .max(0.0)
            .sqrt();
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
            let vesc = (2.0 * model.cgrav[k] * model.m[k]
                / model.r[k].max(1.0e-99))
            .max(0.0)
            .sqrt();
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
        "log_j_rot" => {
            MesaCellValue::Float(safe_log10(if model.controls.rotation_flag {
                model.j_rot[k].abs()
            } else {
                0.0
            }))
        }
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
            let ratio = if ledd > 0.0 { model.lum[k] / ledd } else { 0.0 };
            MesaCellValue::Float(safe_log10(ratio.max(1.0e-12)))
        }
        "log_Lrad_div_Ledd" => {
            MesaCellValue::Float(safe_log10(get_lrad_div_ledd(model, k)))
        }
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
        // `p_log_am_nu`: `if_rot(am_nu_rot) + if_rot(am_nu_non_rot)`, both 0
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
        "total_energy" => {
            MesaCellValue::Float(eval_cell_specific_total_energy(model, k))
        }
        "acoustic_radius" => MesaCellValue::Float(prefixes.acoustic_radius[k]),
        "log_acoustic_radius" => {
            MesaCellValue::Float(safe_log10(prefixes.acoustic_radius[k]))
        }
        "acoustic_depth" => MesaCellValue::Float(prefixes.acoustic_depth[k]),
        "log_acoustic_depth" => {
            MesaCellValue::Float(safe_log10(prefixes.acoustic_depth[k]))
        }
        "acoustic_r_div_R_phot" => {
            MesaCellValue::Float(if prefixes.photosphere_acoustic_r > 0.0 {
                prefixes.acoustic_radius[k] / prefixes.photosphere_acoustic_r
            } else {
                0.0
            })
        }

        // `p_rsp_*` scalar columns (`star/private/profile_getval.f90:1924-2020`).
        "rsp_Hp_face" => MesaCellValue::Float(if model.controls.rsp_flag {
            model.aux.rsp.hp_face.get(k).copied().unwrap_or(0.0)
        } else {
            0.0
        }),
        "rsp_Y_face" => {
            let idx = if k == 0 && nz > 1 { 1 } else { k };
            MesaCellValue::Float(if model.controls.rsp_flag {
                model.aux.rsp.y_face_rsp.get(idx).copied().unwrap_or(0.0)
            } else {
                0.0
            })
        }
        "rsp_Lc_div_L" => {
            let idx = if k == 0 && nz > 1 { 1 } else { k };
            MesaCellValue::Float(if model.controls.rsp_flag {
                model.aux.rsp.lc_rsp.get(idx).copied().unwrap_or(0.0)
                    / model.lum[idx]
            } else {
                0.0
            })
        }
        "rsp_Lr_div_L" => MesaCellValue::Float(if model.controls.rsp_flag {
            model.aux.rsp.fr_rsp.get(k).copied().unwrap_or(0.0)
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
                model.aux.rsp.lt_rsp.get(idx).copied().unwrap_or(0.0)
                    / model.lum[idx]
            } else {
                0.0
            })
        }
        "rsp_Et" => MesaCellValue::Float(if model.controls.rsp_flag {
            model.aux.rsp.et_rsp.get(k).copied().unwrap_or(0.0)
        } else {
            0.0
        }),
        "rsp_Pt" => MesaCellValue::Float(if model.controls.rsp_flag {
            model.aux.rsp.ptrb_rsp.get(k).copied().unwrap_or(0.0)
        } else {
            0.0
        }),
        "rsp_Eq" => MesaCellValue::Float(if model.controls.rsp_flag {
            model.aux.rsp.eq_rsp.get(k).copied().unwrap_or(0.0)
        } else {
            0.0
        }),
        "rsp_src_snk" => MesaCellValue::Float(if model.controls.rsp_flag {
            model.aux.rsp.coupl_rsp.get(k).copied().unwrap_or(0.0)
        } else {
            0.0
        }),
        "rsp_Uq" => {
            let idx = if k == 0 && nz > 1 { 1 } else { k };
            MesaCellValue::Float(if model.controls.rsp_flag {
                model.aux.rsp.uq_rsp.get(idx).copied().unwrap_or(0.0)
            } else {
                0.0
            })
        }
        "rsp_Pvsc" => MesaCellValue::Float(if model.controls.rsp_flag {
            model.aux.rsp.pvsc_rsp.get(k).copied().unwrap_or(0.0)
        } else {
            0.0
        }),
        other => unreachable!(
            "validated profile scalar column {other:?} missing evaluator arm"
        ),
    }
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
