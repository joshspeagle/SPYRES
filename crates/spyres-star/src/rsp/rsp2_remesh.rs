// SPDX-License-Identifier: GPL-3.0-or-later
//! Two-zone anchor-temperature remeshing and quasi-hydrostatic `lnT` revision
//! for `RSP2` (`remesh_for_RSP2` in `star/private/hydro_rsp2_support.f90:37-443`).

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_const::{LN10, PI4, SQRT_2_DIV_3};
use spyres_eos::{I_ETA, I_LN_FREE_E};
use spyres_interp1d::interpolate_vector_pm;

use crate::controls::{AtmOption, StarError};
use crate::hydro::vars::{set_hydro_vars_with_skips, SetHydroVarsSkips};
use crate::rsp::rsp2_eqns::eval_rsp2_hp_face_zone;
use crate::state::model::StarModel;

/// Seeds `RSP2` turbulent energy $e_t = w^2$ from face `mlt_vc` when enabling
/// `RSP2_flag` on a model without existing turbulent energy (`star/private/set_flags.f90:361-370`).
///
/// # Errors
/// Returns [`StarError`] if microphysics or convection evaluation fails.
pub fn seed_rsp2_w_from_mlt_vc_if_needed(
    model: &mut StarModel,
) -> Result<(), StarError> {
    let nz = model.nz;
    model.aux.rsp.resize(nz);
    if model.aux.rsp.et_rsp.iter().any(|&et| et > 0.0) {
        return Ok(());
    }
    if model.mlt_vc.len() < nz || model.mlt_vc.iter().all(|&v| v <= 0.0) {
        crate::micro::micro::set_basic_vars(model)?;
        crate::micro::micro::do_eos(model)?;
        crate::micro::micro::do_kap(model)?;
        crate::hydro::brunt_surf::do_brunt_b(model)?;
        crate::hydro::vars::set_mlt_vars(model)?;
    }
    if model.mlt_vc.len() < nz {
        return Ok(());
    }
    for k in 0..nz {
        let vc0 = model.mlt_vc[k];
        let vc1 = model.mlt_vc.get(k + 1).copied().unwrap_or(0.0);
        let wk = 0.5 * (vc0 + vc1) / SQRT_2_DIV_3;
        model.aux.rsp.et_rsp[k] = wk * wk;
        model.aux.rsp.w_start[k] = wk;
    }
    Ok(())
}

/// `get_PT_surf`, internal to `remesh_for_RSP2`
/// (`star/private/hydro_rsp2_support.f90:125-152`): `set_phot_info` for
/// `s% Teff`, then `get_atm_PT` (`star/private/atm_support.f90:37-108`) at
/// `tau_factor*tau_base` with the surface `L`, `r`, `m` and `cgrav`.
/// Returns `(P_surf, T_surf)`.
fn get_pt_surf(model: &mut StarModel) -> Result<(f64, f64), StarError> {
    let teff = crate::io::report::set_phot_info(model);
    let tau_surf = model.controls.tau_factor * model.tau_base;
    let (l, r, m, cgrav) =
        (model.lum[0], model.r[0], model.m[0], model.cgrav[0]);
    if !tau_surf.is_finite() {
        // `get_atm_PT` returns `ierr = -1` (`atm_support.f90:62-67`).
        return Err(StarError::InvalidInput(format!(
            "get_P_surf failed in get_atm_PT: bad tau_surf {tau_surf} (star/private/hydro_rsp2_support.f90:141)"
        )));
    }
    let sp = match model.controls.atm_option {
        AtmOption::TTau => crate::hydro::brunt_surf::eval_grey_t_tau_surf(
            model, tau_surf, l, r, m, cgrav, teff,
        ),
        AtmOption::Table => {
            crate::hydro::brunt_surf::get_table(model, l, r, m, cgrav, teff)
        }
        AtmOption::IrradiatedGrey => {
            crate::hydro::brunt_surf::eval_irradiated_surf(model)
        }
        // `get_atm_PT` sends every other option to `get_legacy`, which
        // stops ('Unknown value for atm_option',
        // `star/private/atm_support.f90:96-102, 984-994`).
        AtmOption::FixedTeff
        | AtmOption::FixedTsurf
        | AtmOption::FixedPsurf
        | AtmOption::FixedPsurfAndTsurf => Err(StarError::InvalidInput(
            String::from(
                "mesa_error: Unknown value for atm_option in get_legacy \
                 (star/private/atm_support.f90:984-994)",
            ),
        )),
    }
    .map_err(|e| {
        StarError::InvalidInput(format!(
            "get_P_surf failed in get_atm_PT (star/private/hydro_rsp2_support.f90:141): {e}"
        ))
    })?;
    Ok((spyres_math::exp(sp.ln_p), spyres_math::exp(sp.ln_t)))
}

fn remesh_err(what: &str, line: u32) -> StarError {
    StarError::InvalidInput(format!(
        "remesh_for_RSP2: {what} (star/private/hydro_rsp2_support.f90:{line})"
    ))
}

/// Remeshes `model` onto the `RSP2` two-region anchor-temperature Lagrangian
/// mass grid (`RSP2_nz`, `RSP2_nz_outer`, `RSP2_T_anchor`, `RSP2_dq_1_factor`)
/// with piecewise-monotonic cubic interpolation and revises $\ln T_k$ for
/// quasi-hydrostatic equilibrium (`remesh_for_RSP2`,
/// `star/private/hydro_rsp2_support.f90:37-443`).
///
/// Like upstream, this does not re-evaluate the model on the new mesh: the
/// caller follows it with `set_qs`, `set_m_and_dm`, `set_dm_bar` and
/// `set_vars` (`star/private/set_flags.f90:411-418`). Cells `1..nz` keep
/// their pre-remesh microphysics until then, and `T` is not updated from
/// `lnT`, as upstream leaves `s% T`.
///
/// # Errors
/// Returns [`StarError`] at each upstream `mesa_error`: `RSP2_nz > nz`,
/// `setvars` or `get_PT_surf` failure, `RSP2_T_anchor <= T_surf`, a bad
/// `xm_anchor`, a bad outer-grid logarithm, non-monotonic radii, a bad
/// density, or a `solve_eos_given_DP` failure. Also returns an error for
/// `RSP2_nz_outer > RSP2_nz` (upstream writes past `xm`), a one-cell grid
/// (upstream reads `dm(0)`), and an interpolation failure (upstream ignores
/// its `ierr` and keeps the previous, at first uninitialized, `v_new`).
///
/// At `k == 1` of `revise_lnT_for_QHSE` the surface `get_kap` and
/// `get_PT_surf` recheck (`:392-414`) runs on the remeshed `nz` cells, where
/// upstream still has `s% nz = nz_old`; only the photosphere search of
/// `set_phot_info` can see the difference.
pub fn remesh_for_rsp2(model: &mut StarModel) -> Result<(), StarError> {
    let nz_old = model.nz;
    let nz = model.controls.rsp2.nz;
    if nz == nz_old {
        // `assume have already done remesh for RSP2` (`:56`).
        return Ok(());
    }
    if nz > nz_old {
        return Err(remesh_err("cannot increase nz", 57));
    }
    // `setvars` (`:96-123`): `unpack_xh` and `set_hydro_vars` with `skip_net`,
    // `skip_neu`, `skip_grads`, `skip_rotation`, `skip_brunt`,
    // `skip_other_cgrav`, `skip_mixing_info`, `skip_set_cz_bdy_mass` and
    // `skip_mlt`.
    set_hydro_vars_with_skips(
        model,
        true,
        true,
        SetHydroVarsSkips::remesh_for_rsp2(),
    )
    .map_err(|e| remesh_err(&format!("failed in setvars: {e}"), 59))?;
    // `old_L1`, `old_r1` are only printed (`:60-61, 89-90`).
    crate::io::report::set_phot_info(model);
    let (p_surf, _t_surf) = get_pt_surf(model)?;

    // `set_xm_old` (`:154-163`).
    let mut xm_old = vec![0.0_f64; nz_old + 1];
    let mut xm_mid_old = vec![0.0_f64; nz_old];
    for k in 1..nz_old {
        xm_old[k] = xm_old[k - 1] + model.dm[k - 1];
    }
    xm_old[nz_old] = model.xmstar;
    for k in 0..nz_old {
        xm_mid_old[k] = xm_old[k] + 0.5 * model.dm[k];
    }

    // `find_xm_anchor` (`:165-189`): `xm_old(nz_old)` when no cell reaches
    // `RSP2_T_anchor`.
    let lnt_anchor = spyres_math::log(model.controls.rsp2.t_anchor);
    if lnt_anchor <= model.ln_t[0] {
        return Err(remesh_err(
            &format!(
                "T_anchor < T_surf: {} {}",
                model.controls.rsp2.t_anchor,
                spyres_math::exp(model.ln_t[0])
            ),
            171,
        ));
    }
    let mut xm_anchor = xm_old[nz_old - 1];
    for k in 1..nz_old {
        if model.ln_t[k] >= lnt_anchor {
            let (xmm1, xm00) = (xm_old[k - 1], xm_old[k]);
            let (lntm1, lnt00) = (model.ln_t[k - 1], model.ln_t[k]);
            xm_anchor =
                xmm1 + (xm00 - xmm1) * (lnt_anchor - lntm1) / (lnt00 - lntm1);
            if !xm_anchor.is_finite() || xm_anchor <= 0.0 {
                return Err(remesh_err(
                    &format!("bad xm_anchor {xm_anchor} at cell {}", k + 1),
                    184,
                ));
            }
            break;
        }
    }

    // `set_xm_new` (`:191-238`): sets `xm`, `dm`, `m`, `dq`, `q`, `dm_bar`.
    let nz_outer = model.controls.rsp2.nz_outer;
    if nz_outer > nz {
        return Err(remesh_err(
            &format!(
                "RSP2_nz_outer ({nz_outer}) > RSP2_nz ({nz}) writes past xm(1:nz+1)"
            ),
            203,
        ));
    }
    if nz < 2 {
        return Err(remesh_err(
            "RSP2_nz < 2 reads dm(0) in revise_lnT_for_QHSE",
            357,
        ));
    }
    let dq_1_factor = model.controls.rsp2.dq_1_factor;
    let dxm_outer = xm_anchor / (nz_outer as f64 - 1.0 + dq_1_factor);
    // `xm(nz+1)` is never set upstream; its interpolated values are unused
    // and the interpolation is sequential, so it does not affect `1:nz`.
    let mut xm = vec![0.0_f64; nz + 1];
    let mut dm_new = vec![0.0_f64; nz];
    xm[1] = dxm_outer * dq_1_factor;
    dm_new[0] = xm[1];
    for k in 2..=nz_outer {
        xm[k] = xm[k - 1] + dxm_outer;
        dm_new[k - 1] = dxm_outer;
    }
    let mut lnx = spyres_math::log(xm[nz_outer]);
    if !lnx.is_finite() {
        return Err(remesh_err(
            &format!("bad lnx {lnx} at {}", nz_outer + 1),
            209,
        ));
    }
    let dlnx =
        (spyres_math::log(model.xmstar) - lnx) / ((nz - nz_outer) as f64);
    for k in (nz_outer + 1)..nz {
        lnx += dlnx;
        xm[k] = spyres_math::exp(lnx);
        dm_new[k - 1] = xm[k] - xm[k - 1];
    }
    dm_new[nz - 1] = model.xmstar - xm[nz - 1];
    xm[nz] = model.xmstar;
    let mut xm_mid = vec![0.0_f64; nz];
    for k in 0..nz - 1 {
        xm_mid[k] = 0.5 * (xm[k] + xm[k + 1]);
    }
    xm_mid[nz - 1] = 0.5 * (xm[nz - 1] + model.xmstar);

    let pm = |x_old: &[f64], v_old: &[f64], x_new: &[f64]| {
        interpolate_vector_pm(x_old, v_old, x_new).map_err(|e| {
            remesh_err(&format!("interpolate_vector_pm: {e}"), 247)
        })
    };
    // Face values: `v_old(nz_old+1)` is the center value (`:240-252`).
    let face = |vals: &[f64], center: f64| {
        let mut v_old = vals[..nz_old].to_vec();
        v_old.push(center);
        pm(&xm_old, &v_old, &xm)
    };
    let lnr_new = face(
        &model.ln_r,
        spyres_math::log(f_max_mesa(1.0, model.r_center)),
    )?;
    let lum_new = face(&model.lum, model.l_center)?;
    let v_new = if model.layout.i_v.is_some() {
        Some(face(&model.v, model.v_center)?)
    } else {
        None
    };
    let lnt_new = pm(&xm_mid_old, &model.ln_t[..nz_old], &xm_mid)?;
    let w_old: Vec<f64> = (0..nz_old)
        .map(|k| model.aux.rsp.et_rsp[k].sqrt())
        .collect();
    let w_new = pm(&xm_mid_old, &w_old, &xm_mid)?;
    let species = model.species;
    let mut xa_new = vec![0.0_f64; nz * species];
    for j in 0..species {
        let col_old: Vec<f64> =
            (0..nz_old).map(|k| model.xa[k * species + j]).collect();
        let col_new = pm(&xm_mid_old, &col_old, &xm_mid)?;
        for k in 0..nz {
            xa_new[k * species + j] = col_new[k];
        }
    }

    // Cells `1..nz` of the star now take the new mesh values; the rest of
    // their state is the pre-remesh state of those cells.
    let mut next = model.clone();
    next.resize_zones(nz);
    next.dm[..nz].copy_from_slice(&dm_new);
    next.m[0] = next.mstar;
    next.q[0] = 1.0;
    next.dq[0] = next.dm[0] / next.xmstar;
    for k in 1..nz {
        next.m[k] = next.m[k - 1] - next.dm[k - 1];
        next.dq[k] = next.dm[k] / next.xmstar;
        next.q[k] = next.q[k - 1] - next.dq[k - 1];
    }
    next.set_dm_bar();

    // `check_new_lnR` (`:254-270`).
    for k in 0..nz {
        next.ln_r[k] = lnr_new[k];
        next.r[k] = spyres_math::exp(next.ln_r[k]);
    }
    for k in 0..nz - 1 {
        if next.r[k] <= next.r[k + 1] {
            return Err(remesh_err(
                &format!("bad r at {}: {} {}", k + 1, next.r[k], next.r[k + 1]),
                263,
            ));
        }
    }
    if next.r[nz - 1] <= next.r_center {
        return Err(remesh_err(
            &format!("bad r center: {} {}", next.r[nz - 1], next.r_center),
            268,
        ));
    }
    next.lum[..nz].copy_from_slice(&lum_new[..nz]);
    if let Some(v_new) = v_new {
        next.v[..nz].copy_from_slice(&v_new[..nz]);
    }

    // `set_new_lnd` (`:272-291`).
    for k in 0..nz {
        let r300 = spyres_math::pow3(next.r[k]);
        let r3p1 = if k + 1 < nz {
            spyres_math::pow3(next.r[k + 1])
        } else {
            spyres_math::pow3(next.r_center)
        };
        let vol = (PI4 / 3.0) * (r300 - r3p1);
        next.rho[k] = next.dm[k] / vol;
        next.lnd[k] = spyres_math::log(next.rho[k]);
        if !next.lnd[k].is_finite() {
            return Err(remesh_err(
                &format!("bad lnd {} at {}", next.lnd[k], k + 1),
                288,
            ));
        }
    }

    // `interpolate1_cell_val` for `lnT` and `w`, `interpolate1_xa`, and
    // `rescale_xa` (`:293-326`).
    next.ln_t[..nz].copy_from_slice(&lnt_new[..nz]);
    for k in 0..nz {
        next.aux.rsp.et_rsp[k] = w_new[k] * w_new[k];
    }
    for k in 0..nz {
        let row = &mut xa_new[k * species..(k + 1) * species];
        let sum_xa = row.iter().fold(0.0_f64, |acc, &x| acc + x);
        for x in row {
            *x /= sum_xa;
        }
    }
    next.xa = xa_new;

    revise_lnt_for_qhse(&mut next, p_surf)?;

    // `set_Hp_face` (`:421-441`) for `k = 1..nz`.
    for k in 0..nz {
        next.aux.rsp.hp_face[k] = eval_rsp2_hp_face_zone(&next, k);
    }
    next.pack_xh();
    *model = next;
    Ok(())
}

/// `revise_lnT_for_QHSE`, internal to `remesh_for_RSP2`
/// (`star/private/hydro_rsp2_support.f90:328-419`). `s% lnPeos(k)` is set to
/// `log10(P)/ln10`, as upstream writes it at `:361`.
fn revise_lnt_for_qhse(
    next: &mut StarModel,
    p_surf: f64,
) -> Result<(), StarError> {
    let nz = next.nz;
    let mut p_m1 = p_surf;
    for k in 0..nz {
        let dm_face = if k + 1 < nz {
            next.dm_bar[k]
        } else {
            0.5 * (next.dm[k - 1] + next.dm[k])
        };
        let p_00 = p_m1
            + next.cgrav[k] * next.m[k] * dm_face
                / (PI4 * spyres_math::pow4(next.r[k]));
        let log_p = spyres_math::log10(p_00);
        next.ln_peos[k] = log_p / LN10;
        next.peos[k] = p_00;
        let log_rho = next.lnd[k] / LN10;
        let log_t_guess = next.ln_t[k] / LN10;
        let log_t_tol = 1.0e-11;
        let log_p_tol = 1.0e-11;
        let inv = crate::micro::eos_support::solve_eos_given_dp(
            next,
            k,
            next.cell_xa(k),
            log_rho,
            log_p,
            log_t_guess,
            log_t_tol,
            log_p_tol,
        )
        .map_err(|e| {
            remesh_err(
                &format!("solve_eos_given_DP failed at {}: {e}", k + 1),
                384,
            )
        })?;
        next.ln_t[k] = inv.log10_result * LN10;
        p_m1 = p_00;
        if k == 0 {
            // `:392-414`: opacity of cell 1 from `get_kap` with the
            // `solve_eos_given_DP` results ("assume zbar is set": the
            // pre-remesh `s% zbar(1)`), stored in `s% opacity(1)` for the
            // atmosphere, then `get_PT_surf`, whose `P_surf`/`T_surf` are only
            // printed (`:410-412`). Upstream runs it with `s% nz = nz_old`;
            // here the photosphere search sees the remeshed `nz` cells.
            let res = &inv.eos;
            let log_t = inv.log10_result;
            let xa1 = next.cell_xa(0).to_vec();
            let kap = get_kap_explicit(
                next,
                1,
                next.zbar[0],
                &xa1,
                log_rho,
                log_t,
                [
                    res.res[I_LN_FREE_E],
                    res.d_dlnd[I_LN_FREE_E],
                    res.d_dln_t[I_LN_FREE_E],
                ],
                [res.res[I_ETA], res.d_dlnd[I_ETA], res.d_dln_t[I_ETA]],
            )
            .map_err(|e| {
                remesh_err(&format!("get_kap failed at 1: {e}"), 401)
            })?;
            next.opacity[0] = kap;
            get_pt_surf(next).map_err(|e| {
                remesh_err(&format!("get_PT_surf failed at 1: {e}"), 408)
            })?;
        }
    }
    Ok(())
}

/// `get_kap` (`star/private/kap_support.f90:204-526`) for cell `k1`
/// (1-based) with explicit composition and EOS arguments, as
/// `revise_lnT_for_QHSE` calls it (`star/private/hydro_rsp2_support.f90:393-398`).
/// `lnfree_e` and `eta` are `(value, d/dlnRho, d/dlnT)`. Returns `kap`.
#[allow(clippy::too_many_arguments)]
fn get_kap_explicit(
    model: &mut StarModel,
    k1: usize,
    zbar: f64,
    xa: &[f64],
    log_rho: f64,
    log_t: f64,
    lnfree_e: [f64; 3],
    eta: [f64; 3],
) -> Result<f64, StarError> {
    use crate::micro::op_mono::{
        blend_op_mono, get_kap_op_mono, op_mono_may_be_active,
        species_names_and_weights, species_z_and_a, OpMonoCell, OpMonoKap,
    };
    let catalog = spyres_chem::NuclideCatalog::builtin_ref();
    let nuc = |cid: usize| catalog.get_by_id(cid);
    // `:261-288`: C, N, O, Ne mass fractions and their range check.
    let (mut xc, mut xn, mut xo, mut xne) = (0.0, 0.0, 0.0, 0.0);
    for (&cid, &x) in model.chem_id.iter().zip(xa) {
        match nuc(cid).map_or(0, |n| n.z) {
            6 => xc += x,
            7 => xn += x,
            8 => xo += x,
            10 => xne += x,
            _ => {}
        }
    }
    const EPS: f64 = 1.0e-6;
    if [xc, xn, xo, xne].iter().any(|&v| v < -EPS || v > 1.0 + EPS) {
        return Err(StarError::MicrophysicsError(format!(
            "get_kap: bad mass fraction xc={xc} xn={xn} xo={xo} xne={xne} (ierr = -1, star/private/kap_support.f90:276-288)"
        )));
    }
    // `get_XYZ` (`star/private/star_utils.f90:2029-2043`): `net_iso` order
    // `h1, h2` and `he3, he4`.
    let frac = |name: &str| {
        catalog
            .get_nuclide_index(name)
            .and_then(|cid| model.chem_id.iter().position(|&c| c == cid))
            .map(|j| xa[j])
    };
    let mut xh = 0.0;
    for name in ["h1", "h2"] {
        if let Some(x) = frac(name) {
            xh += x;
        }
    }
    let xh = f_min_mesa(1.0, f_max_mesa(0.0, xh));
    let mut xhe = 0.0;
    for name in ["he3", "he4"] {
        if let Some(x) = frac(name) {
            xhe += x;
        }
    }
    let xhe = f_min_mesa(1.0, f_max_mesa(0.0, xhe));
    let z = f_min_mesa(1.0, f_max_mesa(0.0, 1.0 - (xh + xhe)));
    if xh < 0.0 || xhe < 0.0 || z < 0.0 {
        return Err(StarError::MicrophysicsError(format!(
            "get_kap: negative mass fraction xh={xh} xhe={xhe} Z={z} (ierr = -1, star/private/kap_support.f90:292-300)"
        )));
    }
    if model.controls.use_simple_es_for_kap {
        return Ok(0.2 * (1.0 + xh));
    }
    // `:309-466`: OP mono opacity or blend weight.
    let op = &model.controls.op_mono;
    let (species, z_and_a, factors) = if op_mono_may_be_active(op) {
        (
            species_names_and_weights(&model.chem_id)?,
            species_z_and_a(&model.chem_id)?,
            if op.is_hu() {
                crate::micro::other_hooks::op_mono_factors(model)?
            } else {
                Vec::new()
            },
        )
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };
    let m: &StarModel = model;
    let op_mono_kap = get_kap_op_mono(
        &m.controls.op_mono,
        &m.kap_config,
        &OpMonoCell {
            k: k1,
            log_rho,
            log_t,
            zbar,
            xa,
            species: &species,
            z_and_a: &z_and_a,
            factors: &factors,
            use_other_kap: m.controls.use_other_kap,
        },
    )?;
    if let OpMonoKap::OpMono { kap, .. } = op_mono_kap {
        return Ok(kap);
    }
    // `:481-493`: `other_kap_get` or `kap_get`.
    let (kap, dlnkap_dlnd, dlnkap_dlnt) = if m.controls.use_other_kap {
        let hook = m.aux.other_kap_get.clone().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                crate::micro::other_hooks::NULL_OTHER_KAP_GET_ERROR,
            ))
        })?;
        let args = crate::micro::other_hooks::OtherKapGetArgs {
            model: m,
            k: k1,
            kap_config: &m.kap_config,
            chem_id: &m.chem_id,
            xa,
            log10_rho: log_rho,
            log10_t: log_t,
            lnfree_e: lnfree_e[0],
            d_lnfree_e_dlnrho: lnfree_e[1],
            d_lnfree_e_dlnt: lnfree_e[2],
            eta: eta[0],
            d_eta_dlnrho: eta[1],
            d_eta_dlnt: eta[2],
        };
        let out = hook.0.other_kap_get(&args).map_err(|e| {
            StarError::MicrophysicsError(format!("other_kap_get failed: {e}"))
        })?;
        (out.kap, out.dlnkap_dlnrho, out.dlnkap_dlnt)
    } else {
        let out = spyres_kap::kap_get(
            &m.kap_config,
            &m.chem_id,
            xa,
            log_rho,
            log_t,
            lnfree_e[0],
            lnfree_e[1],
            lnfree_e[2],
            eta[0],
            eta[1],
            eta[2],
        )
        .map_err(|e| {
            StarError::MicrophysicsError(format!("kap_get failed: {e}"))
        })?;
        (out.kap, out.dlnkap_dln_rho, out.dlnkap_dln_t)
    };
    // `:509-523`: blend with the OP mono opacity.
    if let OpMonoKap::Blend { beta, lnkap_op } = op_mono_kap {
        let (kap, _, _) =
            blend_op_mono(beta, lnkap_op, kap, dlnkap_dlnd, dlnkap_dlnt);
        return Ok(kap);
    }
    Ok(kap)
}
