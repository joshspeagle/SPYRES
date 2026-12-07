// SPDX-License-Identifier: GPL-3.0-or-later
//! Verbatim MESA `26.4.1` predictive mixing (`star/private/predictive_mix.f90`).
//!
//! Expands convective boundaries outward or inward cell-by-cell under a
//! trial-mixed homogeneous composition (including the nuclear burning
//! correction $\dot{X}_{\mathrm{nuc}}\Delta t$), solving the EOS at fixed
//! $(P_{\mathrm{gas}}, T)$ and re-evaluating opacity and MLT with
//! $\nabla_{L,\mathrm{comp}} = 0$ (Schwarzschild criterion). Updates
//! `model.d_mix`, `model.conv_vel`, `model.mixing_type`, `model.aux.mixing.cdc`,
//! and `model.aux.mixing.cz_bdy_dq` while leaving cell compositions and EOS
//! state restored to their pre-trial values.

use spyres_chem::NuclideCatalog;
use spyres_const::{MixingType, AMU, BOLTZM, FOUR_PI};
use spyres_num::find0;

use crate::controls::StarError;
use crate::hydro::vars::do1_mlt_2;
use crate::micro::micro::eval_kap_for_range;
use crate::mix::mixing_micro::{
    eval_uniform_xa_eos_kap_range, CellRangeSnapshot,
};
use crate::state::model::StarModel;

/// Applies MESA `26.4.1` predictive mixing across all located convective
/// boundaries (`add_predictive_mixing` in `star/private/predictive_mix.f90:35-193`).
///
/// Returns the total number of faces newly converted to
/// [`MixingType::ConvectiveMixing`].
///
/// # Errors
/// Returns [`StarError`] if a predictive mixing parameter set specifies an
/// invalid selector/isotope name, if both `do_conv_premix` and predictive
/// mixing are enabled simultaneously, if EOS/opacity/MLT evaluation fails, or
/// if a non-finite `d_mix` value is produced.
pub fn add_predictive_mixing(
    model: &mut StarModel,
) -> Result<usize, StarError> {
    let nz = model.nz;
    let n_bdy = model.aux.mixing.conv_bdy_loc.len();
    let predictive_sets = model.controls.mix_wind.predictive_sets.clone();
    let mut total_faces = 0_usize;

    if nz >= 2
        && n_bdy > 0
        && predictive_sets.iter().any(|ps| ps.predictive_mix)
    {
        let mut mix_mask = vec![false; nz];

        let conv_bdy_loc = model.aux.mixing.conv_bdy_loc.clone();
        let conv_bdy_q = model.aux.mixing.conv_bdy_q.clone();
        let top_conv_bdy = model.aux.mixing.top_conv_bdy.clone();
        let burn_h = model.aux.mixing.burn_h_conv_region.clone();
        let burn_he = model.aux.mixing.burn_he_conv_region.clone();
        let burn_z = model.aux.mixing.burn_z_conv_region.clone();

        for i in 0..n_bdy {
            // Skip surface boundary (`conv_bdy_loc(i) == 1` in 1-based Fortran).
            if conv_bdy_loc[i] == 0 {
                continue;
            }

            for (j, ps) in predictive_sets.iter().enumerate() {
                if !ps.predictive_mix {
                    continue;
                }

                let match_zone_type = match ps.zone_type.trim_end() {
                    "burn_H" => burn_h[i],
                    "burn_He" => burn_he[i],
                    "burn_Z" => burn_z[i],
                    "nonburn" => !(burn_h[i] || burn_he[i] || burn_z[i]),
                    "any" => true,
                    other => {
                        return Err(StarError::InvalidInput(format!(
                            "Invalid predictive_zone_type({}): '{other}'",
                            j + 1
                        )));
                    }
                };

                let is_core_zone =
                    i == 0 && model.r_center == 0.0 && top_conv_bdy[i];
                let is_surf_zone = if top_conv_bdy[i] {
                    conv_bdy_loc[i] == 0
                } else {
                    conv_bdy_loc.get(i + 1).copied() == Some(0)
                };

                let match_zone_loc = match ps.zone_loc.trim_end() {
                    "core" => is_core_zone,
                    "shell" => !(is_core_zone || is_surf_zone),
                    "surf" => is_surf_zone,
                    "any" => true,
                    other => {
                        return Err(StarError::InvalidInput(format!(
                            "Invalid predictive_zone_loc({}): '{other}'",
                            j + 1
                        )));
                    }
                };

                let match_bdy_loc = match ps.bdy_loc.trim_end() {
                    "bottom" => !top_conv_bdy[i],
                    "top" => top_conv_bdy[i],
                    "any" => true,
                    other => {
                        return Err(StarError::InvalidInput(format!(
                            "Invalid predictive_bdy_loc({}): '{other}'",
                            j + 1
                        )));
                    }
                };

                if !(match_zone_type && match_zone_loc && match_bdy_loc) {
                    continue;
                }

                if conv_bdy_q[i] < ps.bdy_q_min || conv_bdy_q[i] > ps.bdy_q_max
                {
                    continue;
                }

                if model.controls.do_conv_premix {
                    return Err(StarError::InvalidInput(String::from(
                        "Predictive mixing and convective premixing cannot be enabled at the same time",
                    )));
                }

                total_faces +=
                    do_predictive_mixing(model, i, j, &mut mix_mask)?;

                // Apply at most a single predictive mixing set per boundary.
                break;
            }
        }
    }

    // Upstream runs `check_loop` (`star/private/predictive_mix.f90:181-189`)
    // on `s% D_mix(1:nz)` even when `n_bdy == 0` or every `predictive_mix`
    // flag is `.false.`.
    for k in 0..nz {
        if !model.d_mix[k].is_finite() {
            return Err(StarError::ConvergenceFailure(format!(
                "add_predictive_mixing produced non-finite d_mix at face {k}: {}",
                model.d_mix[k]
            )));
        }
    }

    Ok(total_faces)
}

#[allow(clippy::too_many_lines)]
fn do_predictive_mixing(
    model: &mut StarModel,
    i: usize,
    j: usize,
    mix_mask: &mut [bool],
) -> Result<usize, StarError> {
    let nz = model.nz;
    let species = model.species;
    let ps = model.controls.mix_wind.predictive_sets[j].clone();

    // `MAX(ps% predictive_superad_thresh, 0._dp)` (`star/private/predictive_mix.f90:254`;
    // `predictive_mix.o:37ab` `maxsd 0x40(%rsp), %xmm0`: `dst = 0.0`, `src = superad_thresh`).
    let superad_thresh = spyres_autodiff::f_max_mesa(0.0, ps.superad_thresh);
    let catalog = NuclideCatalog::builtin_ref();

    let ar_name = ps.avoid_reversal.trim();
    let iso_r: Option<usize> = if ar_name.is_empty() {
        None
    } else if let Some(entry) = catalog.get_by_name(ar_name) {
        let Some(slot) = model.net_iso.get(entry.chem_id).copied().flatten()
        else {
            return Err(StarError::InvalidInput(format!(
                "predictive_avoid_reversal isotope '{}' missing from network \
                 (star/private/predictive_mix.f90:251, 434-436; #169)",
                ps.avoid_reversal
            )));
        };
        Some(slot)
    } else {
        return Err(StarError::InvalidInput(format!(
            "Invalid isotope name in predictive_avoid_reversal: '{}'",
            ps.avoid_reversal
        )));
    };

    let li_name = ps.limit_ingestion.trim();
    let (iso_i, ingest_factor): (Option<usize>, f64) = if li_name.is_empty() {
        (None, 0.0)
    } else if let Some(entry) = catalog.get_by_name(li_name) {
        let Some(slot) = model.net_iso.get(entry.chem_id).copied().flatten()
        else {
            return Err(StarError::InvalidInput(format!(
                "predictive_limit_ingestion isotope '{}' missing from network \
                 (star/private/predictive_mix.f90:301, 450-456; #169)",
                ps.limit_ingestion
            )));
        };
        (Some(slot), ps.ingestion_factor)
    } else {
        return Err(StarError::InvalidInput(format!(
            "Invalid isotope name in predictive_limit_ingestion: '{}'",
            ps.limit_ingestion
        )));
    };

    // Determine cell indices spanning the initial convection zone, including
    // the cells containing the actual convective boundaries (`star/private/predictive_mix.f90:283-313`).
    let n_bdy = model.aux.mixing.conv_bdy_loc.len();
    let outward = model.aux.mixing.top_conv_bdy[i];
    let (k_top_cz, k_bot_cz) = if outward {
        let k_bot = if i == 0 {
            nz - 1
        } else {
            if model.aux.mixing.top_conv_bdy[i - 1] {
                return Err(StarError::InvalidInput(format!(
                    "Double top boundary in predictive_mix; i={i}"
                )));
            }
            model.aux.mixing.conv_bdy_loc[i - 1].saturating_sub(1)
        };
        let k_top = model.aux.mixing.conv_bdy_loc[i];
        (k_top, k_bot)
    } else {
        let k_bot = model.aux.mixing.conv_bdy_loc[i].saturating_sub(1);
        let k_top = if i + 1 == n_bdy {
            0
        } else {
            if !model.aux.mixing.top_conv_bdy[i + 1] {
                return Err(StarError::InvalidInput(format!(
                    "Double bottom boundary in predictive_mix; i={i}"
                )));
            }
            model.aux.mixing.conv_bdy_loc[i + 1]
        };
        (k_top, k_bot)
    };

    if k_top_cz > k_bot_cz || k_bot_cz >= nz {
        return Ok(0);
    }

    let mut xa_cz = vec![0.0_f64; species];
    let mut xa_cz_burn = vec![0.0_f64; species];
    eval_abundances(model, k_bot_cz, k_top_cz, &mut xa_cz, &mut xa_cz_burn)?;

    let mut ledoux_extension = model.controls.use_ledoux_criterion;

    let mut k_bot_ez = k_bot_cz;
    let mut k_top_ez = k_top_cz;
    let mut xa_ez = vec![0.0_f64; species];
    let mut xa_ez_burn = vec![0.0_f64; species];
    eval_abundances(model, k_bot_ez, k_top_ez, &mut xa_ez, &mut xa_ez_burn)?;

    let mut xa_mz = vec![0.0_f64; species];
    let mut xa_mz_burn = vec![0.0_f64; species];
    let mut d_arr = vec![0.0_f64; nz];
    let mut vc_arr = vec![0.0_f64; nz];
    let mut grada_arr = vec![0.0_f64; nz];
    let mut gradr_arr = vec![0.0_f64; nz];

    // Use signed indices during `search_loop` so boundary exit + back-off
    // mirrors 1-based Fortran `k_top_mz < 1` / `k_bot_mz > s%nz` verbatim.
    let mut k_top_mz_i = k_top_cz as isize;
    let mut k_bot_mz_i = k_bot_cz as isize;
    let nz_i = nz as isize;

    loop {
        if outward {
            k_top_mz_i -= 1;
        } else {
            k_bot_mz_i += 1;
        }

        if (outward && k_top_mz_i < 0) || (!outward && k_bot_mz_i >= nz_i) {
            break;
        }

        let k_top_mz = k_top_mz_i as usize;
        let k_bot_mz = k_bot_mz_i as usize;

        eval_abundances(
            model,
            k_bot_mz,
            k_top_mz,
            &mut xa_mz,
            &mut xa_mz_burn,
        )?;

        let (k_a, k_b) = eval_mixing_coeffs(
            model,
            k_bot_mz,
            k_top_mz,
            &xa_mz_burn,
            &mut d_arr,
            &mut vc_arr,
            &mut grada_arr,
            &mut gradr_arr,
        )?;

        if ledoux_extension {
            // Check unmixed Schwarzschild stability across `k_a..=k_b`.
            let all_schwarzschild = (k_a..=k_b)
                .all(|k| model.gradr[k] > model.aux.mixing.grada_face[k]);
            if all_schwarzschild {
                k_bot_ez = k_bot_mz;
                k_top_ez = k_top_mz;
                eval_abundances(
                    model,
                    k_bot_ez,
                    k_top_ez,
                    &mut xa_ez,
                    &mut xa_ez_burn,
                )?;
            } else {
                ledoux_extension = false;
            }
        }

        if !ledoux_extension {
            if let Some(ir) = iso_r {
                let s_mz = (xa_mz_burn[ir] - xa_ez[ir]) < 0.0;
                let s_ez = (xa_ez_burn[ir] - xa_ez[ir]) < 0.0;
                if s_mz != s_ez {
                    break;
                }
            }

            if let Some(ii) = iso_i {
                let dm_mz: f64 = model.dm[k_top_mz..=k_bot_mz].iter().sum();
                let dm_ez: f64 = model.dm[k_top_ez..=k_bot_ez].iter().sum();
                let m_ingest = xa_mz[ii] * dm_mz - xa_ez[ii] * dm_ez;
                let k_lim = if outward { k_a } else { k_b };
                let m_ingest_limit = eval_ingest_limit(
                    model,
                    &grada_arr,
                    &gradr_arr,
                    ingest_factor,
                    k_lim,
                );
                if m_ingest > m_ingest_limit {
                    break;
                }
            }
        }

        // Check growing boundary face for non-convective exit.
        if (outward && gradr_arr[k_a] < grada_arr[k_a])
            || (!outward && gradr_arr[k_b] < grada_arr[k_b])
        {
            break;
        }

        // Check interior faces for split-zone proximity (`superad_thresh`).
        let superad_min =
            eval_superad_min(&gradr_arr, &grada_arr, outward, k_a, k_b);
        if superad_min <= superad_thresh {
            break;
        }
    }

    // Back off the mixing by one zone (`star/private/predictive_mix.f90:497-503`).
    if outward {
        k_top_mz_i += 1;
    } else {
        k_bot_mz_i -= 1;
    }
    let k_top_mz = k_top_mz_i as usize;
    let k_bot_mz = k_bot_mz_i as usize;

    // Verbatim `star/private/predictive_mix.f90:507-514`: upstream checks `ANY(mix_mask)`
    // and then writes `.false.` rather than `.true.` in the `else` branch
    // (tracked under #169 / #266).
    if mix_mask[k_top_mz..=k_bot_mz].iter().any(|&v| v) {
        return Err(StarError::ConvergenceFailure(String::from(
            "Double predictive mixing overlap detected",
        )));
    }
    mix_mask[k_top_mz..=k_bot_mz].fill(false);

    if (outward && k_top_mz == k_top_cz) || (!outward && k_bot_mz == k_bot_cz) {
        return Ok(0);
    }

    // Re-evaluate mixed abundances and mixing coefficients at the backed-off extent.
    eval_abundances(model, k_bot_mz, k_top_mz, &mut xa_mz, &mut xa_mz_burn)?;
    let (k_a_eval, k_b_eval) = eval_mixing_coeffs(
        model,
        k_bot_mz,
        k_top_mz,
        &xa_mz_burn,
        &mut d_arr,
        &mut vc_arr,
        &mut grada_arr,
        &mut gradr_arr,
    )?;

    // Update `cdc`, `d_mix`, `conv_vel`, and `mixing_type` across newly mixed faces,
    // stopping if an adjacent convection zone is encountered (`star/private/predictive_mix.f90:550-583`).
    let mut updated_faces = 0_usize;
    let mut k_b_final = if outward { k_a_eval } else { k_b_eval };

    if outward {
        // Iterate `k = k_top_cz` down to `k_a_eval` inclusive (`dk = -1`).
        let mut k = k_top_cz;
        loop {
            if model.mixing_type[k] == MixingType::ConvectiveMixing {
                k_b_final = k + 1;
                break;
            }
            apply_predicted_face(model, k, d_arr[k], vc_arr[k]);
            updated_faces += 1;
            if k <= k_a_eval {
                break;
            }
            k -= 1;
        }
    } else {
        // Iterate `k = k_bot_cz + 1` up to `k_b_eval` inclusive (`dk = +1`).
        for k in (k_bot_cz + 1)..=k_b_eval {
            if model.mixing_type[k] == MixingType::ConvectiveMixing {
                k_b_final = k - 1;
                break;
            }
            apply_predicted_face(model, k, d_arr[k], vc_arr[k]);
            updated_faces += 1;
        }
    }

    // Update sub-cell boundary mass fraction `cz_bdy_dq` (`star/private/predictive_mix.f90:589-621`).
    if outward {
        model.aux.mixing.cz_bdy_dq[k_top_cz] = 0.0;
        if k_b_final > 0 {
            let dg0 = model.aux.mixing.grada_face[k_b_final - 1]
                - model.gradr[k_b_final - 1];
            let dg1 = grada_arr[k_b_final] - gradr_arr[k_b_final];
            if dg0 * dg1 < 0.0 {
                let x0 = find0(0.0, dg0, model.dq[k_top_mz], dg1);
                if !(0.0..=model.dq[k_top_mz]).contains(&x0) {
                    return Err(StarError::ConvergenceFailure(format!(
                        "bad cz_bdy_dq in do_predictive_mixing: k={k_top_mz}, x0={x0}, dq={}",
                        model.dq[k_top_mz]
                    )));
                }
                model.aux.mixing.cz_bdy_dq[k_top_mz] = x0;
            }
        }
    } else {
        model.aux.mixing.cz_bdy_dq[k_bot_cz] = 0.0;
        if k_b_final + 1 < nz {
            let dg0 = grada_arr[k_b_final] - gradr_arr[k_b_final];
            let dg1 = model.aux.mixing.grada_face[k_b_final + 1]
                - model.gradr[k_b_final + 1];
            if dg0 * dg1 < 0.0 {
                let x0 = find0(0.0, dg0, model.dq[k_bot_mz], dg1);
                if !(0.0..=model.dq[k_bot_mz]).contains(&x0) {
                    return Err(StarError::ConvergenceFailure(format!(
                        "bad cz_bdy_dq in do_predictive_mixing: k={k_bot_mz}, x0={x0}, dq={}",
                        model.dq[k_bot_mz]
                    )));
                }
                model.aux.mixing.cz_bdy_dq[k_bot_mz] = x0;
            }
        }
    }

    Ok(updated_faces)
}

fn apply_predicted_face(
    model: &mut StarModel,
    k: usize,
    d_val: f64,
    vc_val: f64,
) {
    let rho = if k > 0 {
        (model.dq[k - 1] * model.rho[k] + model.dq[k] * model.rho[k - 1])
            / (model.dq[k - 1] + model.dq[k])
    } else {
        model.rho[k]
    };
    let factor = FOUR_PI * model.r[k] * model.r[k] * rho;
    model.aux.mixing.cdc[k] = factor * factor * d_val;
    model.d_mix[k] = d_val;
    model.conv_vel[k] = vc_val;
    model.mixing_type[k] = MixingType::ConvectiveMixing;
}

fn eval_superad_min(
    gradr: &[f64],
    grada: &[f64],
    outward: bool,
    k_a: usize,
    k_b: usize,
) -> f64 {
    let (lo, hi) = if outward {
        (k_a + 1, k_b)
    } else {
        (k_a, k_b.saturating_sub(1))
    };
    if lo > hi {
        return f64::MAX;
    }
    let mut min_ratio = f64::MAX;
    for k in lo..=hi {
        let ratio = gradr[k] / grada[k];
        if ratio < min_ratio {
            min_ratio = ratio;
        }
    }
    min_ratio - 1.0
}

/// Evaluates mass-weighted mean abundances over cells `k_top..=k_bot` without
/// and with the nuclear burning increment `dxdt_nuc * dt`
/// (`eval_abundances` in `star/private/predictive_mix.f90:633-667`).
pub(crate) fn eval_abundances(
    model: &StarModel,
    k_bot: usize,
    k_top: usize,
    xa: &mut [f64],
    xa_burn: &mut [f64],
) -> Result<(), StarError> {
    let sp = model.species;
    // Upstream reads `s% dxdt_nuc` unconditionally
    // (`star/private/predictive_mix.f90:654`); a model without the array
    // cannot supply the burning correction.
    if model.dxdt_nuc.len() != model.nz * sp {
        return Err(StarError::InvalidInput(format!(
            "predictive_mix eval_abundances: dxdt_nuc has length {}, expected nz*species = {}",
            model.dxdt_nuc.len(),
            model.nz * sp
        )));
    }
    let mc: f64 = model.dm[k_top..=k_bot].iter().sum();
    if sp == 0 {
        return Ok(());
    }
    let dt = model.dt;

    for l in 0..sp {
        let mut s_xa = 0.0;
        let mut s_burn = 0.0;
        for k in k_top..=k_bot {
            let dm_k = model.dm[k];
            let idx = k * sp + l;
            s_xa += dm_k * model.xa[idx];
            s_burn += dm_k * model.dxdt_nuc[idx] * dt;
        }
        let x_raw = s_xa / mc;
        // `MAX(MIN(x, 1._dp), 0._dp)` (`star/private/predictive_mix.f90:659-663`;
        // `predictive_mix.o:2a73..2a7b, 2b94..2b9c`: `minsd 1.0, dst` then `maxsd 0.0, dst`).
        xa[l] = spyres_autodiff::f_max_mesa(
            spyres_autodiff::f_min_mesa(x_raw, 1.0),
            0.0,
        );
        xa_burn[l] = spyres_autodiff::f_max_mesa(
            spyres_autodiff::f_min_mesa(x_raw + s_burn / mc, 1.0),
            0.0,
        );
    }

    let sum_xa: f64 = xa.iter().sum();
    for v in xa.iter_mut() {
        *v /= sum_xa;
    }
    let sum_burn: f64 = xa_burn.iter().sum();
    for v in xa_burn.iter_mut() {
        *v /= sum_burn;
    }
    Ok(())
}

/// Evaluates trial mixing coefficients (`D`, `vc`, `grada`, `gradr`) across
/// faces `k_a..=k_b` (`k_top_mz + 1 ..= k_bot_mz`) under homogenized
/// composition `xa_mx` at fixed `(Pgas, T)` (`eval_mixing_coeffs` in
/// `star/private/predictive_mix.f90:670-859`).
///
/// After the trial, the saved cell EOS state and composition are put back and
/// the cell opacities and face MLT values are recomputed rather than copied
/// back: upstream calls `do_kap_for_cell` on every cell of the mixed region
/// and then `do1_mlt_2` with its default arguments (`mixing_length_alpha` and
/// the `use_Ledoux_criterion` composition term) on every face
/// (`star/private/predictive_mix.f90:813-852`). The recomputed `gradT`,
/// `mlt_*` and `L_conv` therefore reflect the restored state, including any
/// difference between the default MLT arguments and those of the earlier
/// call that produced the values on entry.
#[allow(clippy::too_many_arguments)]
fn eval_mixing_coeffs(
    model: &mut StarModel,
    k_bot_mz: usize,
    k_top_mz: usize,
    xa_mx: &[f64],
    d_out: &mut [f64],
    vc_out: &mut [f64],
    grada_out: &mut [f64],
    gradr_out: &mut [f64],
) -> Result<(usize, usize), StarError> {
    let k_a = k_top_mz + 1;
    let k_b = k_bot_mz;

    let cell_snap = CellRangeSnapshot::capture(model, k_top_mz, k_bot_mz);

    let result = (|| -> Result<(), StarError> {
        eval_uniform_xa_eos_kap_range(model, k_top_mz, k_bot_mz, xa_mx)?;
        // `do1_mlt_2` updates each face `k` in place before reading out MLT results.
        #[allow(clippy::manual_memcpy)]
        for k in k_a..=k_b {
            // `do1_mlt_2(..., s% alpha_mlt(k), 0._dp)`
            // (`star/private/predictive_mix.f90:801-802`).
            let alpha_k = model.aux.mixing.alpha_mlt[k];
            // Explicitly pass `gradL_composition_term = 0.0` (Schwarzschild).
            let _ = do1_mlt_2(model, k, Some(alpha_k), Some(0.0))?;
            d_out[k] = model.mlt_d[k];
            // MESA `star/private/predictive_mix.f90:806`: `vc(k) = s% mlt_vc(k)`.
            vc_out[k] = model.mlt_vc[k];
            grada_out[k] = model.aux.mixing.grada_face[k];
            gradr_out[k] = model.gradr[k];
        }
        Ok(())
    })();

    // Put back the saved cell EOS state and composition
    // (`restore_cell_loop`, `star/private/predictive_mix.f90:815-841`). The
    // trial only overwrote those fields and the opacities, so restoring the
    // whole snapshot is equivalent.
    cell_snap.restore(model);
    // Upstream returns `ierr` from a failed trial EOS or opacity call before
    // its restore loops (`star/private/predictive_mix.f90:762-779`), and a
    // failed trial `do1_mlt_2` is fatal (`:802`); the error ends the step
    // either way, so the recomputation below runs only after a clean trial.
    result?;

    // Recompute opacity from the restored cell state (`do_kap_for_cell` in
    // `restore_cell_loop`, `star/private/predictive_mix.f90:837-838`).
    eval_kap_for_range(model, k_top_mz, k_bot_mz)?;
    // Recompute face MLT with default arguments (`restore_face_loop`,
    // `star/private/predictive_mix.f90:848-854`).
    for k in k_a..=k_b {
        let _ = do1_mlt_2(model, k, None, None)?;
    }
    Ok((k_a, k_b))
}

/// Evaluates the Spruit (2015) mass ingestion limit at face `k`
/// (`eval_ingest_limit` in `star/private/predictive_mix.f90:930-963`).
pub(crate) fn eval_ingest_limit(
    model: &StarModel,
    grada: &[f64],
    gradr: &[f64],
    ingest_factor: f64,
    k: usize,
) -> f64 {
    let t_face = if k == 0 {
        model.t[0]
    } else {
        let alfa = model.dq[k - 1] / (model.dq[k - 1] + model.dq[k]);
        let beta = 1.0 - alfa;
        alfa * model.t[k] + beta * model.t[k - 1]
    };
    ingest_factor
        * (AMU * model.lum[k] / (BOLTZM * t_face))
        * (1.0 - grada[k] / gradr[k])
        * model.dt
}

#[cfg(test)]
#[path = "../unit_tests/inline/mix_predictive_mix.rs"]
mod tests;
