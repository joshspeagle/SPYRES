// SPDX-License-Identifier: GPL-3.0-or-later
//! Sub-cell convective/mixing boundary summaries, burning-zone contours,
//! `StepReportContext`, shock diagnostics, and entropy reporting
//! (`star/private/report.f90`, `mix_info.f90`, `star_utils.f90`).

use spyres_chem::NUM_CATEGORIES;
use spyres_const::{AMU, AVO, KERG, LN10, L_SUN, M_SUN, PI, R_SUN, SECYER};
use spyres_turb::MixingType;

use super::scalars::{
    center_value, center_value_by, eval_photosphere_info,
    eval_surf_avg_rotation_info, safe_log10, PhotosphereInfo,
    SurfAvgRotationInfo,
};
use crate::controls::StarError;
use crate::evolve::support::eval_total_energy_integrals;
use crate::mix::mixing_state::MAX_NUM_MIXING_REGIONS;
use crate::state::core_boundaries::{
    compute_core_masses, compute_power_categories, CoreMasses, PowerCategories,
};
use crate::state::model::StarModel;

/// Sub-cell convective/semiconvective boundary offset `cz_bdy_dq` matching
/// `set_cz_boundary_info` (`star/private/mix_info.f90:428-469`).
#[must_use]
pub fn eval_cz_bdy_dq(model: &StarModel) -> Vec<f64> {
    let nz = model.nz;
    let mut cz_bdy_dq = vec![0.0; nz];
    if nz < 2 {
        return cz_bdy_dq;
    }
    for k in 0..(nz - 1) {
        let mt1 = model.mixing_type[k];
        let mt2 = model.mixing_type[k + 1];
        if mt1 == mt2 {
            continue;
        }
        let (dg0, dg1) = if mt1 == MixingType::ConvectiveMixing
            || mt2 == MixingType::ConvectiveMixing
        {
            (
                model.gradl[k] - model.gradr[k],
                model.gradl[k + 1] - model.gradr[k + 1],
            )
        } else if mt1 == MixingType::SemiconvectiveMixing
            || mt2 == MixingType::SemiconvectiveMixing
        {
            // `s% grada_face(k-1)`, `s% grada_face(k)` with upstream
            // `k` = this `k + 1` (`mix_info.f90:454-455`).
            let gf = &model.aux.mixing.grada_face;
            (gf[k] - model.gradr[k], gf[k + 1] - model.gradr[k + 1])
        } else {
            continue;
        };
        if dg0 * dg1 >= 0.0 {
            continue;
        }
        let x0 = spyres_num::find0(0.0, dg0, model.dq[k], dg1);
        if !x0.is_nan() && model.dq[k] >= 0.0 {
            cz_bdy_dq[k] = x0.clamp(0.0, model.dq[k]);
        }
    }
    cz_bdy_dq
}

/// Convective-core mass and top-2 convective / total mixing region bounds
/// (`star/private/mix_info.f90:472-529` and `star/private/report.f90:456-501, 595-730, 1389-1417`).
#[derive(Debug, Clone, Default)]
pub struct ConvAndMixSummary {
    /// Sub-cell boundary offsets `cz_bdy_dq[0..nz]`.
    pub cz_bdy_dq: Vec<f64>,
    /// Convective core mass in $M_\odot$ (`mass_conv_core`).
    pub mass_conv_core: f64,
    /// Semiconvective + convective core mass in $M_\odot$ (`mass_semiconv_core`).
    pub mass_semiconv_core: f64,
    /// 0-based `(top, bot)` indices of largest convective mixing region (`None` if none).
    pub largest_conv_top_bot: Option<(usize, usize)>,
    /// `[conv_mx1_top, conv_mx1_bot, conv_mx2_top, conv_mx2_bot]` in $q$.
    pub conv_mx_q: [f64; 4],
    /// `[conv_mx1_top_r, conv_mx1_bot_r, conv_mx2_top_r, conv_mx2_bot_r]` in $R_\odot$.
    pub conv_mx_r: [f64; 4],
    /// `[mx1_top, mx1_bot, mx2_top, mx2_bot]` in $q$.
    pub mx_q: [f64; 4],
    /// `[mx1_top_r, mx1_bot_r, mx2_top_r, mx2_bot_r]` in $R_\odot$.
    pub mx_r: [f64; 4],
}

/// Evaluates convective core mass in $M_\odot$ (`set_mass_conv_core`,
/// `star/private/report.f90:456-475`).
#[must_use]
pub fn set_mass_conv_core(model: &StarModel, cz_regions: &[(f64, f64)]) -> f64 {
    let nz = model.nz;
    if nz == 0 {
        return 0.0;
    }
    let dm_limit = model.controls.conv_core_gap_dq_limit * model.xmstar;
    let mut mass_conv_core = 0.0;
    for (j, &(bot_m, top_m)) in cz_regions.iter().enumerate() {
        if bot_m <= model.m[nz - 1] + dm_limit {
            mass_conv_core = top_m / M_SUN;
            let mut prev_top = top_m;
            for &(next_bot, next_top) in &cz_regions[(j + 1)..] {
                if next_bot - prev_top >= dm_limit {
                    break;
                }
                mass_conv_core = next_top / M_SUN;
                prev_top = next_top;
            }
            break;
        }
    }
    mass_conv_core
}

/// Evaluates semiconvective core mass in $M_\odot$ (`set_mass_semiconv_core`,
/// `star/private/report.f90:478-501`).
///
/// Verbatim reproduction of upstream MESA `26.4.1` (`#184` under `#169`):
/// `report.f90:486-492` exits the core scan on `mixing_type(k) == convective_mixing`
/// and then immediately returns because `mixing_type(ktop) /= semiconvective_mixing`,
/// leaving `mass_semiconv_core == mass_conv_core` unconditionally.
#[must_use]
pub fn set_mass_semiconv_core(mass_conv_core: f64) -> f64 {
    mass_conv_core
}

/// Scans mixing regions from surface to center (`get_mixing_regions`,
/// `star/private/report.f90:1389-1417`).
#[must_use]
pub fn get_mixing_regions(
    model: &StarModel,
) -> Vec<(MixingType, usize, usize)> {
    let nz = model.nz;
    let mut regions: Vec<(MixingType, usize, usize)> = Vec::new();
    if nz == 0 {
        return regions;
    }
    let mut cur_type = model.mixing_type[0];
    let mut cur_top = 0_usize;
    for k in 1..nz {
        let prev_type = cur_type;
        cur_type = model.mixing_type[k];
        if cur_type == prev_type && k + 1 < nz {
            continue;
        }
        if prev_type != MixingType::NoMixing {
            let bot = if k + 1 == nz { k } else { k - 1 };
            regions.push((prev_type, cur_top, bot));
            // `if (n == max_num_mixing_regions) exit` (`report.f90:1412`):
            // regions past the hundredth from the surface are never seen.
            if regions.len() == MAX_NUM_MIXING_REGIONS {
                break;
            }
        }
        cur_top = k;
    }
    regions
}

/// Locates the two largest convective mixing regions (`find_conv_mx_regions`,
/// `star/private/report.f90:595-652`).
fn find_conv_mx_regions(
    model: &StarModel,
    cz_bdy_dq: &[f64],
    regions: &[(MixingType, usize, usize)],
) -> (Option<(usize, usize)>, [f64; 4], [f64; 4]) {
    let mut conv1: Option<(f64, usize, usize)> = None;
    let mut conv2: Option<(f64, usize, usize)> = None;
    for &(mt, top, bot) in regions {
        if mt != MixingType::ConvectiveMixing {
            continue;
        }
        let mx_dq: f64 = model.dq[top..=bot].iter().sum();
        if conv1.is_none_or(|(dq1, _, _)| mx_dq > dq1) {
            conv2 = conv1;
            conv1 = Some((mx_dq, top, bot));
        } else if conv2.is_none_or(|(dq2, _, _)| mx_dq > dq2) {
            conv2 = Some((mx_dq, top, bot));
        }
    }
    let mut conv_mx_q = [0.0; 4];
    let mut conv_mx_r = [0.0; 4];
    let largest_conv_top_bot = conv1.map(|(_, top, bot)| {
        conv_mx_q[0] = model.q[top] - cz_bdy_dq[top];
        conv_mx_q[1] = model.q[bot] - cz_bdy_dq[bot];
        conv_mx_r[0] = model.r[top] / R_SUN;
        conv_mx_r[1] = model.r[bot] / R_SUN;
        (top, bot)
    });
    if let Some((_, top, bot)) = conv2 {
        conv_mx_q[2] = model.q[top] - cz_bdy_dq[top];
        conv_mx_q[3] = model.q[bot] - cz_bdy_dq[bot];
        conv_mx_r[2] = model.r[top] / R_SUN;
        conv_mx_r[3] = model.r[bot] / R_SUN;
    }
    (largest_conv_top_bot, conv_mx_q, conv_mx_r)
}

/// Locates the two largest contiguous mixing regions (`find_mx_regions`,
/// `star/private/report.f90:655-730`).
fn find_mx_regions(
    model: &StarModel,
    cz_bdy_dq: &[f64],
    regions: &[(MixingType, usize, usize)],
) -> ([f64; 4], [f64; 4]) {
    let mut mx1: Option<(f64, usize, usize)> = None;
    let mut mx2: Option<(f64, usize, usize)> = None;
    let mut idx = 0_usize;
    while idx < regions.len() {
        let top_pt = regions[idx].1;
        let mut bot_pt = regions[idx].2;
        idx += 1;
        while idx < regions.len() && regions[idx].1 == bot_pt + 1 {
            bot_pt = regions[idx].2;
            idx += 1;
        }
        let mx_dq: f64 = model.dq[top_pt..=bot_pt].iter().sum();
        if mx1.is_none_or(|(dq1, _, _)| mx_dq > dq1) {
            mx2 = mx1;
            mx1 = Some((mx_dq, top_pt, bot_pt));
        } else if mx2.is_none_or(|(dq2, _, _)| mx_dq > dq2) {
            mx2 = Some((mx_dq, top_pt, bot_pt));
        }
    }
    let mut mx_q = [0.0; 4];
    let mut mx_r = [0.0; 4];
    if let Some((_, top, bot)) = mx1 {
        mx_q[0] = model.q[top] - cz_bdy_dq[top];
        mx_q[1] = model.q[bot] - cz_bdy_dq[bot];
        mx_r[0] = model.r[top] / R_SUN;
        mx_r[1] = model.r[bot] / R_SUN;
    }
    if let Some((_, top, bot)) = mx2 {
        mx_q[2] = model.q[top] - cz_bdy_dq[top];
        mx_q[3] = model.q[bot] - cz_bdy_dq[bot];
        mx_r[2] = model.r[top] / R_SUN;
        mx_r[3] = model.r[bot] / R_SUN;
    }
    (mx_q, mx_r)
}

/// Evaluates [`ConvAndMixSummary`] matching `mix_info.f90:472-529` and
/// `report.f90:456-501, 595-730, 1389-1417`.
///
/// # Panics
///
/// Panics if the stored `cz_bot_mass` and `cz_top_mass` differ in length,
/// which only a bug can cause: `set_cz_bdy_mass` writes them together.
#[must_use]
pub fn eval_conv_and_mx_summary(model: &StarModel) -> ConvAndMixSummary {
    let nz = model.nz;
    if nz == 0 || model.controls.rsp_flag {
        return ConvAndMixSummary {
            cz_bdy_dq: vec![0.0; nz],
            ..ConvAndMixSummary::default()
        };
    }
    let cz_bdy_dq = if model.aux.mixing.have_mixing_info
        && model.aux.mixing.cz_bdy_dq.len() == nz
    {
        model.aux.mixing.cz_bdy_dq.clone()
    } else {
        eval_cz_bdy_dq(model)
    };

    // `set_mass_conv_core` reads `s% cz_bot_mass`/`s% cz_top_mass` and
    // `s% n_conv_regions` as the last `set_cz_bdy_mass` left them
    // (`report.f90:456-475`).
    let mx = &model.aux.mixing;
    assert_eq!(
        mx.cz_bot_mass.len(),
        mx.cz_top_mass.len(),
        "cz_bot_mass and cz_top_mass must hold one entry per convective \
         region (set together by set_cz_bdy_mass)"
    );
    let cz_regions: Vec<(f64, f64)> = mx
        .cz_bot_mass
        .iter()
        .copied()
        .zip(mx.cz_top_mass.iter().copied())
        .collect();

    let mass_conv_core = set_mass_conv_core(model, &cz_regions);
    let mass_semiconv_core = set_mass_semiconv_core(mass_conv_core);
    let regions = get_mixing_regions(model);
    let (largest_conv_top_bot, conv_mx_q, conv_mx_r) =
        find_conv_mx_regions(model, &cz_bdy_dq, &regions);
    let (mx_q, mx_r) = find_mx_regions(model, &cz_bdy_dq, &regions);

    ConvAndMixSummary {
        cz_bdy_dq,
        mass_conv_core,
        mass_semiconv_core,
        largest_conv_top_bot,
        conv_mx_q,
        conv_mx_r,
        mx_q,
        mx_r,
    }
}

/// Scans one nuclear burning contour (`find_epsnuc_zone`,
/// `star/private/report.f90:759-851`).
fn find_epsnuc_zone(
    model: &StarModel,
    i_start: &mut isize,
    burn_min1: f64,
    burn_min2: f64,
) -> [f64; 4] {
    const NULL_ZONE: f64 = -20.0;
    let nz = model.nz;
    let find0_m = spyres_num::find0;
    let (mut b1, mut b2, mut b3, mut b4) =
        (NULL_ZONE, NULL_ZONE, NULL_ZONE, NULL_ZONE);
    if *i_start < 0 {
        return [b1, b2, b3, b4];
    }
    let mut burn_zone = 0_u8;
    let (mut prev_m, mut prev_x) = if (*i_start as usize) + 1 < nz {
        let ip = (*i_start as usize) + 1;
        (model.m[ip], model.eps_nuc[ip])
    } else {
        (0.0, 0.0)
    };
    let mut cur_m = 0.0;
    let mut finished_early = false;
    let mut idx = *i_start;
    while idx >= 0 {
        let k = idx as usize;
        cur_m = model.m[k];
        let cur_x = model.eps_nuc[k];
        match burn_zone {
            0 => {
                if cur_x > burn_min2 {
                    b2 = if k + 1 == nz {
                        0.0
                    } else {
                        find0_m(
                            prev_m,
                            prev_x - burn_min2,
                            cur_m,
                            cur_x - burn_min2,
                        )
                    };
                    b1 = b2;
                    burn_zone = 2;
                } else if cur_x > burn_min1 {
                    b1 = if k + 1 == nz {
                        0.0
                    } else {
                        find0_m(
                            prev_m,
                            prev_x - burn_min1,
                            cur_m,
                            cur_x - burn_min1,
                        )
                    };
                    burn_zone = 1;
                }
            }
            1 => {
                if cur_x > burn_min2 {
                    b2 = find0_m(
                        prev_m,
                        prev_x - burn_min2,
                        cur_m,
                        cur_x - burn_min2,
                    );
                    burn_zone = 2;
                } else if cur_x < burn_min1 {
                    b4 = find0_m(
                        prev_m,
                        prev_x - burn_min1,
                        cur_m,
                        cur_x - burn_min1,
                    );
                    *i_start = idx;
                    finished_early = true;
                    break;
                }
            }
            2 => {
                if cur_x < burn_min1 {
                    b4 = find0_m(
                        prev_m,
                        prev_x - burn_min1,
                        cur_m,
                        cur_x - burn_min1,
                    );
                    b3 = b4;
                    *i_start = idx;
                    finished_early = true;
                    break;
                }
                if cur_x < burn_min2 {
                    b3 = find0_m(
                        prev_m,
                        prev_x - burn_min2,
                        cur_m,
                        cur_x - burn_min2,
                    );
                    burn_zone = 3;
                }
            }
            _ => {
                if cur_x < burn_min1 {
                    b4 = find0_m(
                        prev_m,
                        prev_x - burn_min1,
                        cur_m,
                        cur_x - burn_min1,
                    );
                    *i_start = idx;
                    finished_early = true;
                    break;
                }
            }
        }
        prev_m = cur_m;
        prev_x = cur_x;
        idx -= 1;
    }
    if !finished_early {
        *i_start = -1;
        match burn_zone {
            0 => {}
            1 | 3 => b4 = cur_m,
            _ => {
                b3 = cur_m;
                b4 = cur_m;
            }
        }
    }
    [b1, b2, b3, b4]
}

/// Evaluates up to 3 burning-zone enclosed-mass contours `epsnuc_out[0..12]` in
/// grams (`get_burn_zone_info` + `find_epsnuc_zone` in
/// `star/private/report.f90:735-851`, `-20.0` sentinel when absent), returning
/// an explicit error on unmeasured `RSP` paths (`#169`,
/// `#822`, `#991`).
///
/// Upstream skips `get_burn_zone_info` when `RSP_flag` is set
/// (`star/private/report.f90:365`), so `history.f90:433-435` reads
/// `s% burn_zone_mass(4, 3)` (`star_data_step_work.inc:607`) without writing it.
/// MESA `26.4.1` tap measurements across `star/rsp_Cepheid` and
/// `star/rsp_save_and_load_file` (`1,461 / 1,461` history reads) measured
/// `+0.0` (`0x0000000000000000`) on all 12 elements when `RSP_flag` started
/// active on a populated mesh (`nz > 0`) without prior non-`RSP` writes.
/// Transitions from non-`RSP` state (`change_rsp_flag`) or empty meshes are
/// unmeasured and error explicitly.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `model.controls.rsp_flag` is active
/// after non-`RSP` burning-zone state, via `change_rsp_flag`, or with `nz == 0`.
pub fn eval_epsnuc_zones_checked(
    model: &StarModel,
) -> Result<[f64; 12], StarError> {
    const NULL_ZONE: f64 = -20.0;
    let nz = model.nz;
    if model.controls.rsp_flag {
        if nz == 0
            || model.aux.burn_zone_mass_non_rsp_computed
            || (model.controls.rsp2.change_rsp_flag
                && model.controls.rsp2.new_rsp_flag)
        {
            return Err(StarError::InvalidInput(String::from(
                "RSP burn_zone_mass(4,3) is uninitialized upstream (`star_data_step_work.inc:607`, skipped by `report.f90:365`) and only measured as +0.0 for RSP runs starting active on nz > 0 without prior non-RSP history or `change_rsp_flag` (`#169`, `#822`, `#991`)",
            )));
        }
        return Ok([0.0; 12]);
    }
    let mut out = [NULL_ZONE; 12];
    if nz == 0 {
        return Ok(out);
    }
    let burn_min1 = model.controls.output.burn_min1;
    let burn_min2 = model.controls.output.burn_min2;
    let mut i_start: isize = (nz as isize) - 1;
    for zone_slot in 0..3 {
        let base = 4 * zone_slot;
        let [b1, b2, b3, b4] =
            find_epsnuc_zone(model, &mut i_start, burn_min1, burn_min2);
        out[base] = b1;
        out[base + 1] = b2;
        out[base + 2] = b3;
        out[base + 3] = b4;
    }
    Ok(out)
}

/// Evaluates up to 3 burning-zone contours via [`eval_epsnuc_zones_checked`].
#[must_use]
pub fn eval_epsnuc_zones(model: &StarModel) -> [f64; 12] {
    eval_epsnuc_zones_checked(model)
        .expect("eval_epsnuc_zones: unmeasured RSP burn_zone_mass read")
}

fn count_regions(q: &[f64], types: &[i32]) -> (usize, usize, usize) {
    let nz = types.len();
    let mut cnt = 1_usize;
    let mut min_ktop = 0_usize;
    let mut min_kbot = nz - 1;
    let mut prev_qtop = 0.0;
    let mut min_dq = 1.0;
    let mut kbot = nz - 1;
    let mut cur_type = types[nz - 1];
    for k in (0..(nz - 1)).rev() {
        if cur_type == types[k] {
            continue;
        }
        let qtop = q[k + 1];
        let dq = qtop - prev_qtop;
        if dq < min_dq {
            min_dq = dq;
            min_ktop = k + 1;
            min_kbot = kbot;
        }
        kbot = k;
        cnt += 1;
        cur_type = types[k];
        prev_qtop = qtop;
    }
    let dq = 1.0 - prev_qtop;
    if dq < min_dq {
        min_ktop = 0;
        min_kbot = kbot;
    }
    (cnt, min_ktop, min_kbot)
}

fn remove_region(types: &mut [i32], min_ktop: usize, min_kbot: usize) {
    let nz = types.len();
    let new_type = if min_ktop > 0 {
        types[min_ktop - 1]
    } else if min_kbot + 1 < nz {
        types[min_kbot + 1]
    } else {
        return;
    };
    for v in &mut types[min_ktop..=min_kbot] {
        *v = new_type;
    }
}

fn region_top_0based(types: &[i32], j_1based: usize) -> Option<usize> {
    let nz = types.len();
    if nz == 0 || j_1based == 0 {
        return None;
    }
    let mut cnt = 1_usize;
    let mut cur_type = types[nz - 1];
    for k in (0..(nz - 1)).rev() {
        if cur_type == types[k] {
            continue;
        }
        if cnt == j_1based {
            return Some(k + 1);
        }
        cnt += 1;
        cur_type = types[k];
    }
    (cnt == j_1based).then_some(0)
}

/// Evaluates pruned mixing-region history entries `(mix_type, mix_qtop, mix_relr_top)`
/// for slots `1..=max_regions` (`set_mix_types` + `prune_weak_mixing_regions` in
/// `star/private/history.f90:642-853, 1109-1147`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `D_mix_non_rotation` has not been
/// stored for the current mesh (`set_mixing_info` stores it,
/// `star/private/mix_info.f90:281-283`; undefined upstream otherwise, #169).
pub fn eval_history_mixing_regions(
    model: &StarModel,
    cz_bdy_dq: &[f64],
    max_regions: usize,
) -> Result<Vec<(i64, f64, f64)>, StarError> {
    let nz = model.nz;
    if nz == 0 || max_regions == 0 {
        return Ok(vec![(-1, 1.0, 1.0); max_regions]);
    }
    let mut mx_type: Vec<i32> =
        model.mixing_type[..nz].iter().map(|m| m.code()).collect();
    let mut prev_cnt = usize::MAX;
    for _ in 0..nz {
        let (cnt, min_ktop, min_kbot) = count_regions(&model.q[..nz], &mx_type);
        if cnt <= max_regions || cnt >= prev_cnt {
            break;
        }
        prev_cnt = cnt;
        remove_region(&mut mx_type, min_ktop, min_kbot);
    }

    let d_cutoff = model.controls.output.mixing_d_limit_for_log;
    let d_non_rot = stored_d_mix_non_rotation(model)?;
    let no_mix = MixingType::NoMixing.code();
    let semi_mix = MixingType::SemiconvectiveMixing.code();
    let thermo_mix = MixingType::ThermohalineMixing.code();
    for _ in 0..1000 {
        let mut min_ktop = 0_usize;
        let mut min_kbot = nz - 1;
        let mut d_max_in_region = 1.0e99;
        let mut kbot = nz - 1;
        let mut cur_type = mx_type[nz - 1];
        for k in (0..(nz - 1)).rev() {
            if cur_type == mx_type[k] {
                continue;
            }
            if cur_type != no_mix
                && cur_type != thermo_mix
                && cur_type != semi_mix
            {
                let d_max = d_non_rot[(k + 1)..=kbot]
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                if d_max < d_max_in_region {
                    d_max_in_region = d_max;
                    min_ktop = k + 1;
                    min_kbot = kbot;
                }
            }
            kbot = k;
            cur_type = mx_type[k];
        }
        if cur_type == no_mix {
            let d_max = d_non_rot[0..=kbot]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            if d_max < d_max_in_region {
                d_max_in_region = d_max;
                min_ktop = 0;
                min_kbot = kbot;
            }
        }
        if d_max_in_region > d_cutoff || mx_type[min_ktop] == no_mix {
            break;
        }
        for v in &mut mx_type[min_ktop..=min_kbot] {
            *v = no_mix;
        }
    }

    let r_surf = model.r[0].max(1.0e-99);
    let mut out = Vec::with_capacity(max_regions);
    for ii in 1..=max_regions {
        match region_top_0based(&mx_type, ii) {
            None => out.push((-1, 1.0, 1.0)),
            Some(0) => out.push((i64::from(mx_type[0]), 1.0, 1.0)),
            Some(k) => {
                let bdy_dq = cz_bdy_dq.get(k - 1).copied().unwrap_or(0.0);
                let qtop = model.q[k - 1] - bdy_dq;
                let frac = bdy_dq / model.dq[k - 1].max(1.0e-99);
                let r3 = (1.0 - frac) * spyres_math::pow3(model.r[k - 1])
                    + frac * spyres_math::pow3(model.r[k]);
                let relr = spyres_math::pow(r3.max(0.0), 1.0 / 3.0) / r_surf;
                out.push((i64::from(mx_type[k]), qtop, relr));
            }
        }
    }
    Ok(out)
}

/// `s% D_mix_non_rotation(1:nz)` as `set_mixing_info` stored it
/// (`star/private/mix_info.f90:281-283`), read by the history mixing regions
/// (`star/private/history.f90:707, 716`) and the report. Upstream reads the
/// stored array; it is never rebuilt from `D_mix`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when no array is stored for the
/// current mesh: upstream would read storage `set_mixing_info` has not
/// written (undefined, #169).
pub(crate) fn stored_d_mix_non_rotation(
    model: &StarModel,
) -> Result<&[f64], StarError> {
    let v = &model.aux.mixing.d_mix_non_rotation;
    if v.len() == model.nz {
        Ok(&v[..model.nz])
    } else {
        Err(StarError::InvalidInput(format!(
            "D_mix_non_rotation has {} entries for nz = {}: read before \
             set_mixing_info stored it (star/private/mix_info.f90:281-283; \
             undefined upstream, #169)",
            v.len(),
            model.nz
        )))
    }
}

/// Evaluates burning-region history entries `(burn_type, burn_qtop, burn_relr_top)`
/// for slots `1..=max_regions` (`set_burn_types`, `interpolate_burn_bdy_q`,
/// `interpolate_burn_bdy_r` in `star/private/history.f90:457, 464, 614-639, 856-905, 1081-1108`).
///
/// Reproduces MESA `26.4.1` verbatim (`#185` under `#169`): `history.f90:457, 464`
/// passes `burning_offset` (`240000`) and `burn_relr_offset` (`250000`) as the
/// second argument `b_regions` to `set_burn_types`, so `cnt <= b_regions` holds
/// on the first check and small burning regions are not merged.
#[must_use]
pub fn eval_history_burning_regions(
    model: &StarModel,
    max_regions: usize,
) -> Vec<(i64, f64, f64)> {
    let nz = model.nz;
    if nz == 0 || max_regions == 0 {
        return vec![(-9999, -1.0, -1.0); max_regions];
    }
    let b_type: Vec<i32> = (0..nz)
        .map(|k| {
            let val = model.eps_nuc[k] - model.non_nuc_neu[k];
            let sgn = if val < 0.0 { -1.0 } else { 1.0 };
            (sgn * (1.0 + safe_log10(val.abs())).max(0.0)) as i32
        })
        .collect();

    let r_surf = model.r[0].max(1.0e-99);
    let mut out = Vec::with_capacity(max_regions);
    for ii in 1..=max_regions {
        let Some(k) = region_top_0based(&b_type, ii) else {
            out.push((-9999, -1.0, -1.0));
            continue;
        };
        let bt = i64::from(b_type[k]);
        if k == 0 {
            out.push((bt, model.q[0], model.r[0] / r_surf));
            continue;
        }
        let eps1 = model.eps_nuc[k] - model.non_nuc_neu[k];
        let eps0 = model.eps_nuc[k - 1] - model.non_nuc_neu[k - 1];
        let bv1 = (if eps1 < 0.0 { -1.0 } else { 1.0 }
            * spyres_math::log10(eps1.abs().max(1.0))) as i32;
        let bv0 = (if eps0 < 0.0 { -1.0 } else { 1.0 }
            * spyres_math::log10(eps0.abs().max(1.0))) as i32;
        let eps = spyres_math::powi(10.0_f64, bv0.max(bv1));
        let d0 = eps0 - eps;
        let d1 = eps1 - eps;
        if d0 * d1 >= 0.0 {
            out.push((bt, model.q[k], model.r[k] / r_surf));
        } else {
            let q1 = model.q[k] - 0.5 * model.dq[k];
            let q0 = model.q[k - 1] - 0.5 * model.dq[k - 1];
            let bq = spyres_num::find0(q1, d1, q0, d0);
            let br =
                spyres_num::find0(model.rmid[k], d1, model.rmid[k - 1], d0)
                    / r_surf;
            out.push((bt, bq, br));
        }
    }
    out
}

/// Cached per-step report state shared across all columns of a `history.data`
/// row or `profileN.data` header (`star/private/report.f90:139-376`).
#[derive(Debug, Clone)]
pub struct StepReportContext {
    /// Core boundary masses and indices (`get_core_info`).
    pub cores: CoreMasses,
    /// Integrated nuclear and neutrino luminosities (`set_power_info`).
    pub powers: PowerCategories,
    /// Integrated category luminosities $L_c / L_\odot$ (`L_by_category`).
    pub cat_lum_lsun: [f64; NUM_CATEGORIES],
    /// Central `dq`-averaged category energy rates in $\mathrm{erg\,g^{-1}\,s^{-1}}$ (`center_eps_burn`).
    pub center_eps_burn: [f64; NUM_CATEGORIES],
    /// Photospheric scalars (`get_phot_info` / `set_phot_info`).
    pub phot: PhotosphereInfo,
    /// Surface-averaged rotational quantities (`set_surf_avg_rotation_info`).
    pub surf_rot: SurfAvgRotationInfo,
    /// Convective core and mixing-region summary (`ConvAndMixSummary`).
    pub mix: ConvAndMixSummary,
    /// Up to 3 burning-zone contours `epsnuc_out[0..12]` in grams (`get_burn_zone_info`).
    pub epsnuc_out: [f64; 12],
    /// Global energy components `(ie, pe, ke_rad, ke_rot, et_turb, e_tot)` in erg (`eval_total_energy_integrals`).
    pub energies_erg: (f64, f64, f64, f64, f64, f64),
    /// Total spin angular momentum $\sum_k \overline{\Delta m}_k j_{\mathrm{rot},k}$ in $\mathrm{g\,cm^2\,s^{-1}}$.
    pub total_angular_momentum: f64,
    /// Kelvin-Helmholtz timescale in years (`kh_timescale` in `report.f90:233`).
    pub kh_timescale_yr: f64,
    /// Nuclear burning timescale in years (`nuc_timescale` in `report.f90:245-249`).
    pub nuc_timescale_yr: f64,
    /// Dynamical timescale in seconds (`dynamic_timescale` in `report.f90:251-255`).
    pub dynamic_timescale_s: f64,
    /// Non-rotational Eulerian mixing diffusivity $D_{\mathrm{mix,non\text{-}rot},k}$ (`D_mix_non_rotation`).
    pub d_mix_non_rotation: Vec<f64>,
}

/// Evaluates central `dq`-averaged energy generation rate for burning category
/// `category_idx` (`set_power_info::center_value_eps_burn`,
/// `star/private/report.f90:116-134`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if zone arrays are shorter than `model.nz`.
pub fn center_value_eps_burn(
    model: &StarModel,
    category_idx: usize,
) -> Result<f64, StarError> {
    center_value_by(model, model.nz, |k| {
        model.aux.eps_nuc_categories[k][category_idx]
    })
}

impl StepReportContext {
    /// Computes all per-step report diagnostics from `model`, propagating
    /// explicit `#169` errors from [`eval_epsnuc_zones_checked`] and
    /// array-length errors from [`compute_power_categories`].
    ///
    /// # Errors
    /// Returns [`StarError`] when [`eval_epsnuc_zones_checked`] rejects an
    /// unmeasured `RSP` `burn_zone_mass` path or when [`compute_power_categories`]
    /// / `center_value_by` rejects short zone arrays.
    pub fn compute_checked(model: &StarModel) -> Result<Self, StarError> {
        let epsnuc_out = eval_epsnuc_zones_checked(model)?;
        Self::compute_with_epsnuc(model, epsnuc_out)
    }

    /// Computes all per-step report diagnostics from `model`, propagating
    /// short-array errors from [`compute_power_categories`] and `dq`.
    ///
    /// # Errors
    /// Returns [`StarError`] when [`compute_power_categories`] or
    /// `center_value_by` rejects short zone arrays.
    pub fn compute(model: &StarModel) -> Result<Self, StarError> {
        let epsnuc_out = eval_epsnuc_zones(model);
        Self::compute_with_epsnuc(model, epsnuc_out)
    }

    fn compute_with_epsnuc(
        model: &StarModel,
        epsnuc_out: [f64; 12],
    ) -> Result<Self, StarError> {
        let nz = model.nz;
        let cores = compute_core_masses(model);
        let powers = compute_power_categories(model)?;

        let cat_lum_lsun = powers.l_by_category_lsun;
        let mut center_eps_burn = [0.0; NUM_CATEGORIES];
        if nz > 0 {
            for (c, dst) in center_eps_burn.iter_mut().enumerate() {
                *dst = center_value_eps_burn(model, c)?;
            }
        }

        // Upstream `do_report` (`star/private/report.f90:327`) explicitly calls
        // `call set_phot_info(s)` right before reading `photosphere_*` /
        // `L_phot` / `Teff`, so `StepReportContext` evaluates live rather than
        // reading a cached prior-step snapshot.
        let phot = eval_photosphere_info(model);
        let surf_rot = eval_surf_avg_rotation_info(model);
        let mix = eval_conv_and_mx_summary(model);
        let sh = &model.aux.step_hist;
        let energies_erg = if sh.total_energy_end != 0.0
            && (sh.total_internal_energy_end != 0.0
                || sh.total_gravitational_energy_end != 0.0)
        {
            (
                sh.total_internal_energy_end,
                sh.total_gravitational_energy_end,
                sh.total_radial_kinetic_energy_end,
                sh.total_rotational_kinetic_energy_end,
                sh.total_turbulent_energy_end,
                sh.total_energy_end,
            )
        } else {
            let mut e = eval_total_energy_integrals(model);
            if sh.total_energy_end != 0.0 {
                e.5 = sh.total_energy_end;
            }
            e
        };
        let total_angular_momentum = if model.controls.rotation_flag {
            model
                .dm_bar
                .iter()
                .take(nz)
                .zip(model.j_rot.iter().take(nz))
                .map(|(&dm, &j)| dm * j)
                .sum()
        } else {
            0.0
        };

        // Timescales (`report.f90:233-255`, `eval_kh_timescale = 0.75 * G * M^2 / (R * L)`
        // in `star/private/star_utils.f90:2890-2897`).
        let r_surf = model.r.first().copied().unwrap_or(0.0);
        let l_surf_erg = model.lum.first().copied().unwrap_or(0.0);
        let cgrav0 = model.cgrav.first().copied().unwrap_or(0.0);
        let kh_timescale_yr = if r_surf > 0.0 && l_surf_erg > 0.0 {
            (0.75 * cgrav0 * model.mstar * model.mstar / (r_surf * l_surf_erg))
                / SECYER
        } else {
            1.0e99
        };
        let star_mass_msun = model.mstar / M_SUN;
        let nuc_timescale_yr = if l_surf_erg > 0.0 {
            1.0e10 * star_mass_msun / (l_surf_erg / L_SUN)
        } else {
            1.0e99
        };
        let dynamic_timescale_s = if cgrav0 <= 0.0 || model.mstar <= 0.0 {
            1.0e99
        } else {
            2.0 * PI
                * (spyres_math::pow3(r_surf) / (cgrav0 * model.mstar))
                    .max(0.0)
                    .sqrt()
        };
        let d_mix_non_rotation = stored_d_mix_non_rotation(model)?.to_vec();

        Ok(Self {
            cores,
            powers,
            cat_lum_lsun,
            center_eps_burn,
            phot,
            surf_rot,
            mix,
            epsnuc_out,
            energies_erg,
            total_angular_momentum,
            kh_timescale_yr,
            nuc_timescale_yr,
            dynamic_timescale_s,
            d_mix_non_rotation,
        })
    }

    /// Central specific entropy in $k_{\mathrm{B}}$ per baryon (`center_entropy`
    /// in `star/private/report.f90:189`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if `ln_s` or `dq` length disagrees
    /// with `model.nz`.
    pub fn center_entropy(&self, model: &StarModel) -> Result<f64, StarError> {
        if model.nz == 0 {
            Ok(0.0)
        } else {
            Ok(
                spyres_math::exp(center_value(model, &model.ln_s)?) * AMU
                    / KERG,
            )
        }
    }
}

/// Shock-front diagnostic scalars matching `get_shock_info` and
/// `get_shock_location_info` (`star/private/star_utils.f90:1328-1485`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ShockInfo {
    /// Enclosed baryonic shock mass coordinate in $M_\odot$ (`shock_mass`).
    pub mass_msun: f64,
    /// Relative interior mass coordinate $q$ at the shock (`shock_q`).
    pub q: f64,
    /// Interpolated shock radius in $R_\odot$ (`shock_radius`).
    pub radius_rsun: f64,
    /// Interpolated shock velocity in $\mathrm{cm\,s^{-1}}$ (`shock_velocity`).
    pub velocity_cms: f64,
    /// Pre-shock adiabatic sound speed at `shock_k` in $\mathrm{cm\,s^{-1}}$ (`shock_csound`).
    pub csound_cms: f64,
    /// $\log_{10}(T/\mathrm{K})$ at `shock_k` (`shock_lgT`).
    pub lg_t: f64,
    /// $\log_{10}(\rho/\mathrm{g\,cm^{-3}})$ at `shock_k` (`shock_lgRho`).
    pub lg_rho: f64,
    /// $\log_{10}(P_{\mathrm{eos}}/\mathrm{dyn\,cm^{-2}})$ at `shock_k` (`shock_lgP`).
    pub lg_p: f64,
    /// First adiabatic exponent $\Gamma_1$ at `shock_k` (`shock_gamma1`).
    pub gamma1: f64,
    /// Specific entropy at `shock_k` (`shock_entropy`).
    pub entropy: f64,
    /// Optical depth at `shock_k` (`shock_tau`).
    pub tau: f64,
    /// 1-based shock cell index (`shock_k`, `0` when no shock is detected).
    pub k_1based: usize,
}

/// Evaluates [`ShockInfo`] matching `get_shock_info` and
/// `get_shock_location_info` in `star/private/star_utils.f90:1328-1485`.
#[must_use]
pub fn eval_shock_info(model: &StarModel) -> ShockInfo {
    let nz = model.nz;
    if nz < 3 || !(model.controls.u_flag || model.controls.v_flag) {
        return ShockInfo::default();
    }
    let v = if model.controls.u_flag {
        &model.u
    } else {
        &model.v
    };
    if v.len() < nz || model.csound.len() < nz {
        return ShockInfo::default();
    }

    let mut shock_radius = -1.0_f64;
    let mut k_shock = 0_usize;
    let mut v_div_cs_00 = if model.csound[0] == 0.0 {
        0.0
    } else {
        v[0] / model.csound[0]
    };
    for k in 1..(nz - 1) {
        let v_div_cs_m1 = v_div_cs_00;
        v_div_cs_00 = if model.csound[k] == 0.0 {
            0.0
        } else {
            v[k] / model.csound[k]
        };
        let v_div_cs_max = v_div_cs_00.max(v_div_cs_m1);
        let v_div_cs_min = v_div_cs_00.min(v_div_cs_m1);
        if v_div_cs_max >= 1.0
            && v_div_cs_min < 1.0
            && v[k + 1] > model.csound[k + 1]
        {
            shock_radius = spyres_num::find0(
                model.r[k],
                v_div_cs_00 - 1.0,
                model.r[k - 1],
                v_div_cs_m1 - 1.0,
            );
            k_shock = k - 1;
            break;
        }
        if v_div_cs_min <= -1.0
            && v_div_cs_max > -1.0
            && v[k + 1] < -model.csound[k + 1]
        {
            shock_radius = spyres_num::find0(
                model.r[k],
                v_div_cs_00 + 1.0,
                model.r[k - 1],
                v_div_cs_m1 + 1.0,
            );
            k_shock = k - 1;
            break;
        }
    }

    if shock_radius <= 0.0
        || shock_radius < model.r_center
        || shock_radius > model.r[0]
    {
        return ShockInfo::default();
    }

    let (mass_msun, q, velocity_cms) = if k_shock + 1 < nz {
        let denom = model.r[k_shock + 1] - model.r[k_shock];
        if denom == 0.0 {
            (model.m[k_shock] / M_SUN, model.q[k_shock], v[k_shock])
        } else {
            let alfa = (shock_radius - model.r[k_shock]) / denom;
            let beta = 1.0 - alfa;
            (
                (alfa * model.m[k_shock + 1] + beta * model.m[k_shock]) / M_SUN,
                alfa * model.q[k_shock + 1] + beta * model.q[k_shock],
                alfa * v[k_shock + 1] + beta * v[k_shock],
            )
        }
    } else {
        (model.m[k_shock] / M_SUN, model.q[k_shock], v[k_shock])
    };

    ShockInfo {
        mass_msun,
        q,
        radius_rsun: shock_radius / R_SUN,
        velocity_cms,
        csound_cms: model.csound[k_shock],
        lg_t: model.ln_t[k_shock] / LN10,
        lg_rho: model.lnd[k_shock] / LN10,
        lg_p: model.ln_peos[k_shock] / LN10,
        gamma1: model.gamma1[k_shock],
        // `shock_entropy = s% entropy(k)` (`star/private/star_utils.f90:1482`)
        // after `do_report` has set `s% entropy(k) =
        // exp(s% lnS(k))/(avo*kerg)` (`star/private/report.f90:278`, before
        // `get_shock_info` at `:907`): entropy per baryon in units of `kerg`.
        entropy: eval_cell_entropy_kerg(model, k_shock),
        tau: model.tau[k_shock],
        k_1based: k_shock + 1,
    }
}

/// Specific entropy at cell `k` in units of $k_{\mathrm{B}}$ per baryon
/// (`s% entropy(k) = exp(s% lnS(k))/(avo*kerg)` in
/// `star/private/report.f90:278`).
///
/// Bit-identical (`to_bits()`) to `model.entropy[k]` after `do_report_entropy`,
/// keeping history, profile, and core-removal readers invariant across pre- and
/// post-report calls while matching upstream `s% entropy(k)` after `do_report`.
#[must_use]
#[inline]
pub fn eval_cell_entropy_kerg(model: &StarModel, k: usize) -> f64 {
    spyres_math::exp(model.ln_s[k]) / (AVO * KERG)
}

/// Report-unit entropy update of `do_report` (`report.f90:278-284`:
/// `s% entropy(k) = exp(s% lnS(k))/(avo*kerg)`), and the `surface_h1` store
/// (`report.f90:260`) that `set_RTI_mixing_info` reads.
///
/// Updates `model.entropy[..nz]` in place without modifying `need_to_setvars`,
/// matching upstream `evolve.f90:1774` / `report.f90:278`. Subsequent pre-solve
/// `set_vars` calls run when `need_to_setvars` is set (`adjust_mass` with
/// nonzero `dm`, `conv_premix`, `phase_separation`, `element_diffusion`,
/// `op_split_burn`), rewriting CGS `exp(lnS)` (`micro.f90:470`); when
/// `need_to_setvars` remains `false`, `eval_equations` skips `set_solver_vars`
/// at `solver_iter == 0` (`solver_support.f90:108-118`, mirrored in
/// `eval_henyey_equations_into`), and `solver_iter >= 1` restores CGS via
/// `set_hydro_vars` (`eval_henyey_equations_into` after `set_vars_for_solver`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `entropy` or `ln_s` is shorter than
/// `model.nz`, or [`StarError::MicrophysicsError`] if any updated cell entropy
/// is non-finite (`is_bad(s% entropy(k))` in `report.f90:279-284`).
pub fn do_report_entropy(model: &mut StarModel) -> Result<(), StarError> {
    if model.entropy.len() < model.nz || model.ln_s.len() < model.nz {
        return Err(StarError::InvalidInput(String::from(
            "do_report_entropy: model arrays shorter than nz \
             (star/private/report.f90:276-284)",
        )));
    }
    for k in 0..model.nz {
        let s_kerg = eval_cell_entropy_kerg(model, k);
        if !s_kerg.is_finite() {
            return Err(StarError::MicrophysicsError(format!(
                "do_report_entropy: non-finite entropy at zone {k} \
                 (star/private/report.f90:278-284)"
            )));
        }
        model.entropy[k] = s_kerg;
    }
    // `s% surface_h1 = surface_avg_x(s,h1)` (`star/private/report.f90:260`),
    // read by `set_RTI_mixing_info` (`star/private/mix_info.f90:2010`).
    model.aux.report_surface_h1 =
        Some(crate::io::report::surface_avg_x_by_name(model, "h1"));
    Ok(())
}
