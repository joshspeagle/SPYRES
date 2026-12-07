// SPDX-License-Identifier: GPL-3.0-or-later
//! Binary history row evaluation (`binary/private/binary_history.f90:56-90,507-749`).

use spyres_const::{LSUN, MSUN, PI, RSUN, SECDAY, SECYER, STANDARD_CGRAV};
use spyres_star::{
    eval_surf_avg_rotation_info, safe_log10, MesaCellValue, StarError,
};

use crate::history::columns::BinaryHistoryColumnSpec;
use crate::physics::edd_wind::eval_accreted_material_j;
use crate::system::jdot::eval_star_spin_j;
use crate::system::system::{BinaryCompanion, BinarySystem};

#[inline]
fn map_donor_acc_to_stars<T: Copy>(donor_i: usize, arr: [T; 2]) -> [T; 2] {
    if donor_i == 1 {
        arr
    } else {
        [arr[1], arr[0]]
    }
}

/// Evaluates all requested [`BinaryHistoryColumnSpec`] columns on `sys`
/// matching `binary_history_getval` (`binary/private/binary_history.f90:507-749`).
///
/// # Errors
/// Returns [`StarError`] if a downstream column evaluation fails.
pub fn evaluate_binary_history_row(
    sys: &BinarySystem,
    specs: &[BinaryHistoryColumnSpec],
) -> Result<Vec<(String, MesaCellValue)>, StarError> {
    let m_by_star = sys.star_masses_g();
    // `binary/private/binary_history.f90:544,546,552,554` reads stored
    // `b% r(1..2)` (`star_b_r_cm`), refreshed at `binarydata_init` and
    // `binary_evolve_step` (`binary/private/binary_evolve.f90:92,97,286,291`).
    let r_by_star = sys.star_b_r_cm();
    let acc_slot = usize::from(sys.donor_i == 1);
    let r_a_cm = r_by_star[acc_slot];
    let rl_by_star = map_donor_acc_to_stars(sys.donor_i, sys.rl);
    let comp_mdot_by_star =
        map_donor_acc_to_stars(sys.donor_i, sys.last_mdot.component_mdot);
    let sys_tr_by_star =
        map_donor_acc_to_stars(sys.donor_i, sys.last_mdot.mdot_system_transfer);
    let sys_wind_by_star =
        map_donor_acc_to_stars(sys.donor_i, sys.last_mdot.mdot_system_wind);

    let j_spin_1 = sys.star_ref(1).map_or(0.0, eval_star_spin_j);
    let j_spin_2 = sys.star_ref(2).map_or(0.0, eval_star_spin_j);
    let m_tot = (m_by_star[0] + m_by_star[1]).max(1.0e-99);
    let fixed_xfer = 1.0
        - sys.mass_transfer_alpha
        - sys.mass_transfer_beta
        - sys.mass_transfer_delta;
    // `binary_history.f90` writes the stored `b% edot`, `b% edot_tidal`, and
    // `b% edot_enhance`, reporting the exact terms the orbital update applied
    // (`#175`, `#186`, `#160`).
    let (edot_tot, edot_tidal, edot_enhance) = (
        sys.last_edot.edot_total,
        sys.last_edot.edot_tidal,
        sys.last_edot.edot_enhance,
    );

    // `binary_mdot.f90:562-565, 964-982` and `binary_history.f90:671-675`.
    let (accretion_mode, acc_am_div_kep_am) = if sys.controls.do_j_accretion
        && sys.point_mass_i == 0
        && sys.model_number > 0
        && sys.separation > 0.0
        && r_a_cm > 0.0
    {
        let m_acc = sys.accretor_mass_g();
        let (j_acc, mode) = eval_accreted_material_j(
            sys.donor.mstar,
            m_acc,
            r_a_cm,
            sys.separation,
        );
        let j_kep = (STANDARD_CGRAV * m_acc * r_a_cm).max(0.0).sqrt();
        let ratio = if j_kep > 0.0 { j_acc / j_kep } else { 0.0 };
        (i64::from(mode), ratio)
    } else {
        (0_i64, 0.0)
    };

    let rows = specs
        .iter()
        .map(|sp| {
            let val = match sp.name {
                "model_number" => MesaCellValue::Int(
                    i64::try_from(sys.model_number).unwrap_or(i64::MAX),
                ),
                "age" => MesaCellValue::Float(sys.binary_age_yr),
                "donor_index" => MesaCellValue::Int(
                    i64::try_from(sys.donor_i).unwrap_or(1),
                ),
                "period_days" => MesaCellValue::Float(sys.period / SECDAY),
                "period_hr" => MesaCellValue::Float(sys.period / 3600.0),
                "period_minutes" => MesaCellValue::Float(sys.period / 60.0),
                // Reproduces `binary_history.f90:538` verbatim (`safe_log10(b% separation)` in cm).
                // Reproduces `binary_history.f90:538` verbatim (no division by `Rsun`; `#183` under `#169`).
                "lg_separation" => MesaCellValue::Float(safe_log10(sys.separation)),
                "binary_separation" => MesaCellValue::Float(sys.separation / RSUN),
                "eccentricity" => MesaCellValue::Float(sys.eccentricity),
                "star_1_radius" => MesaCellValue::Float(r_by_star[0] / RSUN),
                "star_2_radius" => MesaCellValue::Float(r_by_star[1] / RSUN),
                "rl_1" => MesaCellValue::Float(rl_by_star[0] / RSUN),
                "rl_2" => MesaCellValue::Float(rl_by_star[1] / RSUN),
                "rl_overflow_1" => {
                    MesaCellValue::Float((r_by_star[0] - rl_by_star[0]) / RSUN)
                }
                "rl_overflow_2" => {
                    MesaCellValue::Float((r_by_star[1] - rl_by_star[1]) / RSUN)
                }
                // `binary_history.f90:555-558`: the stored `b% rl_relative_gap(i)`,
                // not a value recomputed from the current radii (they differ on
                // the step where `binary_set_point_mass_i` turns a star into a
                // point mass, until the next step updates the gaps).
                "rl_relative_overflow_1" => {
                    MesaCellValue::Float(sys.rl_relative_gap_by_star()[0])
                }
                "rl_relative_overflow_2" => {
                    MesaCellValue::Float(sys.rl_relative_gap_by_star()[1])
                }
                // `binary_history.f90:559-574, 434`: non-rotating stars yield
                // IEEE `+Inf` formatted as `-1e99`; point masses return `0.0`.
                "P_rot_div_P_orb_1" => {
                    let v = sys.star_ref(1).map_or(0.0, |s| {
                        let om = eval_surf_avg_rotation_info(s).omega;
                        if sys.period > 0.0 {
                            2.0 * PI / om / sys.period
                        } else {
                            0.0
                        }
                    });
                    MesaCellValue::Float(v)
                }
                "P_rot_div_P_orb_2" => {
                    let v = sys.star_ref(2).map_or(0.0, |s| {
                        let om = eval_surf_avg_rotation_info(s).omega;
                        if sys.period > 0.0 {
                            2.0 * PI / om / sys.period
                        } else {
                            0.0
                        }
                    });
                    MesaCellValue::Float(v)
                }
                // `binary_history.f90:575-578`, `run_binary_support.f90:449-453`:
                // `t_sync_{1,2}` is `0.0` at model 0 and when `do_tidal_sync` is off.
                "lg_t_sync_1" => {
                    MesaCellValue::Float(safe_log10(sys.t_sync[0].abs() / SECYER))
                }
                "lg_t_sync_2" => {
                    MesaCellValue::Float(safe_log10(sys.t_sync[1].abs() / SECYER))
                }
                "star_1_mass" => MesaCellValue::Float(m_by_star[0] / MSUN),
                "lg_star_1_mass" => {
                    MesaCellValue::Float(safe_log10(m_by_star[0] / MSUN))
                }
                "star_2_mass" => MesaCellValue::Float(m_by_star[1] / MSUN),
                "lg_star_2_mass" => {
                    MesaCellValue::Float(safe_log10(m_by_star[1] / MSUN))
                }
                "sum_of_masses" => MesaCellValue::Float(m_tot / MSUN),
                "mass_ratio" => {
                    MesaCellValue::Float(m_by_star[1] / m_by_star[0].max(1.0e-99))
                }
                "obs_mass_ratio" => MesaCellValue::Float(
                    (m_by_star[1] / m_by_star[0].max(1.0e-99))
                        .min(m_by_star[0] / m_by_star[1].max(1.0e-99)),
                ),
                "lg_mtransfer_rate" => MesaCellValue::Float(safe_log10(
                    sys.step_mtransfer_rate.abs() / MSUN * SECYER,
                )),
                "lg_mstar_dot_1" => MesaCellValue::Float(safe_log10(
                    comp_mdot_by_star[0].abs() / MSUN * SECYER,
                )),
                "lg_mstar_dot_2" => MesaCellValue::Float(safe_log10(
                    comp_mdot_by_star[1].abs() / MSUN * SECYER,
                )),
                "lg_system_mdot_1" => MesaCellValue::Float(safe_log10(
                    sys_tr_by_star[0].abs() / MSUN * SECYER,
                )),
                "lg_system_mdot_2" => MesaCellValue::Float(safe_log10(
                    sys_tr_by_star[1].abs() / MSUN * SECYER,
                )),
                "lg_wind_mdot_1" => MesaCellValue::Float(safe_log10(
                    sys_wind_by_star[0].abs() / MSUN * SECYER,
                )),
                "lg_wind_mdot_2" => MesaCellValue::Float(safe_log10(
                    sys_wind_by_star[1].abs() / MSUN * SECYER,
                )),
                "star_1_div_star_2_mass" => {
                    MesaCellValue::Float(m_by_star[0] / m_by_star[1].max(1.0e-99))
                }
                // Reproduces `binary_history.f90:610-612` verbatim (`b% m(i) - initial_mass(i)`,
                // grams minus solar masses; `#183` under `#169`).
                "delta_star_1_mass" => {
                    MesaCellValue::Float(m_by_star[0] - sys.initial_mass_msun[0])
                }
                "delta_star_2_mass" => {
                    MesaCellValue::Float(m_by_star[1] - sys.initial_mass_msun[1])
                }
                "lg_F_irr" => MesaCellValue::Float(safe_log10(
                    sys.donor.controls.irradiation_flux,
                )),
                "fixed_xfer_fraction" => MesaCellValue::Float(fixed_xfer),
                "eff_xfer_fraction" => {
                    let dm_d = sys.last_mdot.component_mdot[0];
                    let dm_a = sys.last_mdot.component_mdot[1];
                    MesaCellValue::Float(if dm_d == 0.0 {
                        1.0
                    } else {
                        (-dm_a) / dm_d
                    })
                }
                "lg_mdot_edd" => MesaCellValue::Float(
                    if sys.controls.limit_retention_by_mdot_edd {
                        safe_log10(sys.last_mdot.mdot_edd / MSUN * SECYER)
                    } else {
                        safe_log10(0.0)
                    },
                ),
                "mdot_edd_eta" => MesaCellValue::Float(
                    if sys.controls.limit_retention_by_mdot_edd {
                        sys.last_mdot.mdot_edd_eta
                    } else {
                        0.0
                    },
                ),
                "lg_accretion_luminosity" => MesaCellValue::Float(safe_log10(
                    sys.last_mdot.accretion_luminosity / LSUN,
                )),
                "bh_spin" => {
                    let spin = match &sys.companion {
                        BinaryCompanion::PointMass {
                            mass_g,
                            m_bh_zero_eq_g,
                            ..
                        } if sys.point_mass_i != 0 => {
                            let eq_m = if sys.eq_initial_bh_mass > 0.0 {
                                sys.eq_initial_bh_mass
                            } else {
                                *m_bh_zero_eq_g
                            };
                            if eq_m > 0.0 {
                                let denom =
                                    (*mass_g).min(6.0_f64.sqrt() * eq_m);
                                let ratio = eq_m / denom.max(1.0e-99);
                                // `binary/private/binary_history.f90:641`:
                                // `18d0*pow2(...)`.
                                (2.0_f64 / 3.0).sqrt()
                                    * ratio
                                    * (4.0
                                        - (18.0 * spyres_math::pow2(ratio)
                                            - 2.0)
                                            .max(0.0)
                                            .sqrt())
                            } else {
                                0.0
                            }
                        }
                        _ => 0.0,
                    };
                    MesaCellValue::Float(spin)
                }
                "v_orb_1" => MesaCellValue::Float(if sys.period > 0.0 {
                    2.0 * PI * m_by_star[1] / m_tot * sys.separation
                        / sys.period
                        / 1.0e5
                } else {
                    0.0
                }),
                "v_orb_2" => MesaCellValue::Float(if sys.period > 0.0 {
                    2.0 * PI * m_by_star[0] / m_tot * sys.separation
                        / sys.period
                        / 1.0e5
                } else {
                    0.0
                }),
                "J_orb" => MesaCellValue::Float(sys.angular_momentum_j),
                "J_spin_1" => MesaCellValue::Float(j_spin_1),
                "J_spin_2" => MesaCellValue::Float(j_spin_2),
                "J_total" => {
                    MesaCellValue::Float(sys.angular_momentum_j + j_spin_1 + j_spin_2)
                }
                "Jdot" => MesaCellValue::Float(sys.jdot),
                "jdot_mb" => MesaCellValue::Float(sys.last_jdot.jdot_mb),
                "jdot_gr" => MesaCellValue::Float(sys.last_jdot.jdot_gr),
                "jdot_ml" => MesaCellValue::Float(sys.last_jdot.jdot_ml),
                "jdot_ls" => MesaCellValue::Float(sys.last_jdot.jdot_ls),
                "jdot_missing_wind" => {
                    MesaCellValue::Float(sys.last_jdot.jdot_missing_wind)
                }
                "extra_jdot" => MesaCellValue::Float(sys.last_jdot.jdot_extra),
                "accretion_mode" => MesaCellValue::Int(accretion_mode),
                "acc_am_div_kep_am" => MesaCellValue::Float(acc_am_div_kep_am),
                "edot" => MesaCellValue::Float(edot_tot),
                "edot_tidal" => MesaCellValue::Float(edot_tidal),
                "edot_enhance" => MesaCellValue::Float(edot_enhance),
                "point_mass_index" => MesaCellValue::Int(
                    i64::try_from(sys.point_mass_i).unwrap_or(0),
                ),
                "ignore_rlof_flag" => MesaCellValue::Int(i64::from(sys.ignore_rlof_flag)),
                other => unreachable!("validated binary history column {other:?} missing evaluator arm"),
            };
            (sp.name.to_owned(), val)
        })
        .collect();
    Ok(rows)
}

/// Converts evaluated binary history columns to `(name, f64)` pairs matching
/// `data_for_binary_history_columns` (`binary/private/binary_history.f90:56-90`)
/// for `append_to_star_history = .true.`.
#[must_use]
pub fn binary_history_row_as_f64_pairs(
    row: &[(String, MesaCellValue)],
) -> Vec<(String, f64)> {
    row.iter()
        .map(|(name, v)| {
            let fv = match *v {
                MesaCellValue::Int(i) => i as f64,
                MesaCellValue::Float(x) => x,
            };
            (name.clone(), fv)
        })
        .collect()
}
