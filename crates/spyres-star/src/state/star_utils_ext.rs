// SPDX-License-Identifier: GPL-3.0-or-later
//! Additional utilities from `star/private/star_utils.f90` (grid iterators,
//! abundance smoothing/mixing/interpolation, total energy integrals, equation
//! partial storage, name lookup, timescales, `safe_div`, and `alpha_RTI` reset).

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_chem::NuclideCatalog;
use spyres_const::{CLIGHT, CRAD, M_SUN, PI, PI4};
use spyres_eos::I_LN_PGAS;
use spyres_interp1d::interp_4_to_1;
use spyres_math::{exp, pow2, pow3, safe_log10};

use crate::controls::StarError;
use crate::evolve::support::eval_delta_m_total_energy_integrals;
use crate::hydro::cell_energy::cell_specific_total_energy;
use crate::hydro::eqns::HenyeySystem;
use crate::micro::micro::get_dtau1;
use crate::state::model::StarModel;
use crate::state::star_ad::{StarAdExt, StarAdOrder1};

/// Executes `do1(model, k)` for each 0-based cell `k` in `klo..=khi`
/// (`foreach_cell` in `star/private/star_utils.f90:170-212`).
///
/// `_use_omp` is accepted to preserve the upstream signature; cells always
/// run sequentially in ascending `k` order to keep `&mut StarModel` aliasing
/// deterministic.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `klo == khi >= model.nz`, or if
/// `klo <= khi` and `khi >= model.nz` (`#169`), and propagates any error from
/// `do1`.
pub fn foreach_cell<F>(
    model: &mut StarModel,
    klo: usize,
    khi: usize,
    _use_omp: bool,
    do1: &mut F,
) -> Result<(), StarError>
where
    F: FnMut(&mut StarModel, usize) -> Result<(), StarError>,
{
    if klo == khi {
        if klo >= model.nz {
            return Err(StarError::InvalidInput(format!(
                "foreach_cell: zone {klo} out of bounds for nz={} \
                 (star/private/star_utils.f90:189-192; #169)",
                model.nz
            )));
        }
        return do1(model, klo);
    }
    if klo > khi {
        return Ok(());
    }
    if khi >= model.nz {
        return Err(StarError::InvalidInput(format!(
            "foreach_cell: range {klo}..={khi} exceeds nz={} \
             (star/private/star_utils.f90:197-209; #169)",
            model.nz
        )));
    }
    for k in klo..=khi {
        do1(model, k)?;
    }
    Ok(())
}

/// Applies `cnt` sequential 3-point in-place smoothing passes to `model.xa` on
/// 0-based inclusive zones `klo..=khi`
/// (`smooth_abundances` in `star/private/star_utils.f90:290-306`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `cnt > 0` hits an upstream
/// out-of-bounds read (`xa(:, k+1)` at `k == nz` when interior loop covers
/// `nz - 1`, or `nz < 2` at boundary endpoints `star/private/star_utils.f90:299-303`;
/// `#169`, `#1323`), or if `model.xa` is shorter than `nz * species`.
pub fn smooth_abundances(
    model: &mut StarModel,
    cnt: usize,
    klo: usize,
    khi: usize,
) -> Result<(), StarError> {
    let nz = model.nz;
    let species = model.species;
    if cnt == 0 {
        model.aux.need_to_setvars = true;
        return Ok(());
    }
    // Upstream `star/private/star_utils.f90:298-305` runs the interior loop
    // over `max(nzlo, 2)..=min(nzhi, nz)` plus boundary updates at `nzhi == nz`
    // (`:302`) and `nzlo == 1` (`:303`) independently of `klo > khi`.
    let run_left_bdy = klo == 0;
    let run_right_bdy = nz > 0 && khi + 1 == nz;
    let (k_start, k_end, run_interior) = if nz > 0 {
        let ks = klo.max(1);
        let ke = khi.min(nz - 1);
        (ks, ke, ks <= ke)
    } else {
        (1, 0, false)
    };
    if !run_left_bdy && !run_right_bdy && !run_interior {
        model.aux.need_to_setvars = true;
        return Ok(());
    }
    if nz < 2 && (run_left_bdy || run_right_bdy) {
        return Err(StarError::InvalidInput(format!(
            "smooth_abundances: boundary stencil reads OOB for nz={nz} \
             (star/private/star_utils.f90:302-303; #169, #1323)"
        )));
    }
    if run_interior && k_end + 1 == nz {
        return Err(StarError::InvalidInput(format!(
            "smooth_abundances: interior loop reaches k=nz-1 ({k_end}) and reads \
             xa(:, nz) out of bounds (star/private/star_utils.f90:299-300; #169, #1323)"
        )));
    }
    if model.xa.len() < nz * species {
        return Err(StarError::InvalidInput(String::from(
            "smooth_abundances: model.xa shorter than nz * species (#169)",
        )));
    }

    for _ in 0..cnt {
        if run_interior {
            for k in k_start..=k_end {
                for j in 0..species {
                    let km1 = model.xa[(k - 1) * species + j];
                    let k00 = model.xa[k * species + j];
                    let kp1 = model.xa[(k + 1) * species + j];
                    model.xa[k * species + j] = (km1 + k00 + kp1) / 3.0;
                }
            }
        }
        if run_right_bdy {
            for j in 0..species {
                let km1 = model.xa[(nz - 2) * species + j];
                let knz = model.xa[(nz - 1) * species + j];
                model.xa[(nz - 1) * species + j] = (km1 + knz + knz) / 3.0;
            }
        }
        if run_left_bdy {
            for j in 0..species {
                let k1 = model.xa[species + j];
                let k0 = model.xa[j];
                model.xa[j] = (k1 + k0 + k0) / 3.0;
            }
        }
    }
    model.aux.need_to_setvars = true;
    Ok(())
}

/// Evaluates `T = exp(xh(i_lnT, k))` at 0-based zone `k`, reading either
/// `xh_in` when `Some` or `model.xh` when `None`
/// (`get_T_from_xh` in `star/private/star_utils.f90:502-513`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k` or `xh` length is out of bounds.
pub fn get_t_from_xh(
    model: &StarModel,
    k: usize,
    xh_in: Option<&[f64]>,
) -> Result<f64, StarError> {
    let xh = xh_in.unwrap_or(&model.xh);
    let nvar = model.layout.nvar_hydro;
    let idx = k
        .checked_mul(nvar)
        .and_then(|b| b.checked_add(model.layout.i_lnt))
        .ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "get_T_from_xh: index overflow",
            ))
        })?;
    let ln_t = *xh.get(idx).ok_or_else(|| {
        StarError::InvalidInput(format!(
            "get_T_from_xh: zone {k} (idx {idx}) out of bounds for len {} \
             (star/private/star_utils.f90:512; #169)",
            xh.len()
        ))
    })?;
    Ok(exp(ln_t))
}

/// Interpolates species `j_1based` abundance to cell outer boundary `k`
/// (0-based `0..sz`) using piecewise-monotonic 4-to-1 interpolation when
/// `2 <= k && k + 1 < sz` and linear `dq`-weighted fallback otherwise
/// (`interp_xa_to_pt` in `star/private/star_utils.f90:814-843`).
///
/// Returns `0.0` when `j_1based == 0`, matching upstream `if (j == 0)`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `sz == 0`, `k >= sz`, `j_1based >
/// species`, or slices are shorter than `sz * species` / `sz` (`#169`).
pub fn interp_xa_to_pt(
    xa: &[f64],
    species: usize,
    j_1based: usize,
    k: usize,
    sz: usize,
    dq: &[f64],
    _debug_str: &str,
) -> Result<f64, StarError> {
    if j_1based == 0 {
        return Ok(0.0);
    }
    if sz == 0 || k >= sz || j_1based > species {
        return Err(StarError::InvalidInput(format!(
            "interp_xa_to_pt: invalid indices (j={j_1based}, species={species}, \
             k={k}, sz={sz}) (star/private/star_utils.f90:814-843; #169)"
        )));
    }
    if xa.len() < sz * species || dq.len() < sz {
        return Err(StarError::InvalidInput(String::from(
            "interp_xa_to_pt: xa or dq shorter than expected (#169)",
        )));
    }
    let j = j_1based - 1;
    let xa_at = |zone: usize| xa[zone * species + j];

    if k == 0 {
        return Ok(xa_at(0));
    }
    if k >= 2 && k + 1 < sz {
        let res = interp_4_to_1(
            0.5 * (dq[k - 2] + dq[k - 1]),
            0.5 * (dq[k - 1] + dq[k]),
            0.5 * (dq[k] + dq[k + 1]),
            0.5 * dq[k - 2] + dq[k - 1],
            xa_at(k - 2),
            xa_at(k - 1),
            xa_at(k),
            xa_at(k + 1),
        );
        if let Ok(v) = res {
            return Ok(f_min_mesa(1.0, f_max_mesa(0.0, v)));
        }
    }
    let linear =
        (xa_at(k) * dq[k - 1] + xa_at(k - 1) * dq[k]) / (dq[k - 1] + dq[k]);
    Ok(f_min_mesa(1.0, f_max_mesa(0.0, linear)))
}

/// Finds the 0-based cell `k` containing interior mass `m` (`g`), returning
/// `model.nz - 1` if no outer shell spans `m`
/// (`find_cell_for_mass` in `star/private/star_utils.f90:905-916`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `model.nz == 0` or `model.m` is
/// shorter than `model.nz` (`#169`).
pub fn find_cell_for_mass(
    model: &StarModel,
    m: f64,
) -> Result<usize, StarError> {
    let nz = model.nz;
    if nz == 0 || model.m.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "find_cell_for_mass: invalid nz={nz} or short m array (len={}) \
             (star/private/star_utils.f90:909-915; #169)",
            model.m.len()
        )));
    }
    for k in 0..(nz - 1) {
        if model.m[k] >= m && m > model.m[k + 1] {
            return Ok(k);
        }
    }
    Ok(nz - 1)
}

/// Integrates optical depth inward from the surface to radius `r` (`cm`),
/// linearly interpolating in `r` within the enclosing shell
/// (`get_tau_at_r` in `star/private/star_utils.f90:1067-1091`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `model.nz == 0` or mesh arrays are
/// shorter than `model.nz`, and propagates [`get_dtau1`] errors.
pub fn get_tau_at_r(model: &StarModel, r: f64) -> Result<f64, StarError> {
    let nz = model.nz;
    if nz == 0
        || model.r.len() < nz
        || model.dm.len() < nz
        || model.opacity.len() < nz
        || model.rmid.len() < nz
    {
        return Err(StarError::InvalidInput(String::from(
            "get_tau_at_r: model arrays empty or shorter than nz \
             (star/private/star_utils.f90:1067-1091; #169)",
        )));
    }
    let mut dtau = get_dtau1(model)?;
    let mut tau_00 = model.controls.tau_factor * model.tau_base;
    let tau_surface = tau_00;
    if r >= model.r[0] {
        return Ok(tau_surface);
    }
    for k in 1..nz {
        let tau_m1 = tau_00;
        tau_00 = tau_m1 + dtau;
        if r < model.r[k - 1] && r >= model.r[k] {
            return Ok((tau_00 * (model.r[k - 1] - r)
                + tau_m1 * (r - model.r[k]))
                / (model.r[k - 1] - model.r[k]));
        }
        dtau = model.dm[k] * model.opacity[k]
            / (PI4 * model.rmid[k] * model.rmid[k]);
    }
    // Upstream `get_tau_at_r = tau_00` before loop returns surface value when
    // `r < r(nz)` without updating inside the loop (`star_utils.f90:1079-1090`).
    Ok(tau_surface)
}

fn check_zero_len(
    name: &str,
    actual: usize,
    required: usize,
) -> Result<(), StarError> {
    if actual < required {
        return Err(StarError::InvalidInput(format!(
            "reset_epsnuc_vectors: {name} len {actual} < required {required} \
             (star/private/star_utils.f90:1544-1560; #169)"
        )));
    }
    Ok(())
}

/// Zeroes nuclear energy generation, burning rate vectors, and their partials
/// across all `model.nz` zones
/// (`reset_epsnuc_vectors` in `star/private/star_utils.f90:1544-1560`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if any nuclear rate or derivative vector
/// is shorter than required for `model.nz` and `model.species` (`#169`).
pub fn reset_epsnuc_vectors(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    let sp = model.species;
    let n_zx = nz.checked_mul(sp).ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "reset_epsnuc_vectors: nz * species overflow",
        ))
    })?;
    let n_zxx = n_zx.checked_mul(sp).ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "reset_epsnuc_vectors: nz * species^2 overflow",
        ))
    })?;
    check_zero_len("eps_nuc", model.eps_nuc.len(), nz)?;
    check_zero_len("d_epsnuc_dlnd", model.d_epsnuc_dlnd.len(), nz)?;
    check_zero_len("d_epsnuc_dlnt", model.d_epsnuc_dlnt.len(), nz)?;
    check_zero_len("d_epsnuc_dx", model.d_epsnuc_dx.len(), n_zx)?;
    check_zero_len(
        "eps_nuc_categories",
        model.aux.eps_nuc_categories.len(),
        nz,
    )?;
    check_zero_len("dxdt_nuc", model.dxdt_nuc.len(), n_zx)?;
    check_zero_len("d_dxdt_nuc_dlnd", model.d_dxdt_nuc_dlnd.len(), n_zx)?;
    check_zero_len("d_dxdt_nuc_dlnt", model.d_dxdt_nuc_dlnt.len(), n_zx)?;
    check_zero_len("d_dxdt_nuc_dx", model.d_dxdt_nuc_dx.len(), n_zxx)?;
    check_zero_len("eps_nuc_neu_total", model.eps_nuc_neu_total.len(), nz)?;

    model.eps_nuc[..nz].fill(0.0);
    model.d_epsnuc_dlnd[..nz].fill(0.0);
    model.d_epsnuc_dlnt[..nz].fill(0.0);
    model.d_epsnuc_dx[..n_zx].fill(0.0);
    model.aux.eps_nuc_categories[..nz].fill([0.0; spyres_chem::NUM_CATEGORIES]);
    model.dxdt_nuc[..n_zx].fill(0.0);
    model.d_dxdt_nuc_dlnd[..n_zx].fill(0.0);
    model.d_dxdt_nuc_dlnt[..n_zx].fill(0.0);
    model.d_dxdt_nuc_dx[..n_zxx].fill(0.0);
    model.eps_nuc_neu_total[..nz].fill(0.0);
    Ok(())
}

/// Inserts abundance partials (`dxam1`, `dxa00`, `dxap1`) for 0-based cell `k`
/// and equation slot `i_eqn` into `sys`
/// (`save_eqn_dxa_partials` in `star/private/star_utils.f90:1586-1600`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if dimensions mismatch, `k >= model.nz`,
/// `i_eqn >= sys.nvar`, or `k + 1 >= model.nz` with non-negligible `dxap1`
/// (`>= 1e-250`) for a column `< sys.nvar` (where upstream `ep1` indexes
/// `x_scale(:, nz+1)` OOB; `#169`, `#1323`).
#[allow(clippy::too_many_arguments)]
pub fn save_eqn_dxa_partials(
    model: &StarModel,
    sys: &mut HenyeySystem,
    k: usize,
    i_eqn: usize,
    species: usize,
    dxam1: &[f64],
    dxa00: &[f64],
    dxap1: &[f64],
    _str_ctx: &str,
) -> Result<(), StarError> {
    let nz = model.nz;
    let nvar_hydro = model.layout.nvar_hydro;
    if k >= nz
        || i_eqn >= sys.nvar
        || dxam1.len() < species
        || dxa00.len() < species
        || dxap1.len() < species
        || sys.x_scale.len() < nz * sys.nvar
    {
        return Err(StarError::InvalidInput(format!(
            "save_eqn_dxa_partials: invalid geometry k={k}/nz={nz}, \
             i_eqn={i_eqn}/nvar={}, species={species}, nvar_hydro={nvar_hydro} \
             (star/private/star_utils.f90:1586-1600; #169)",
            sys.nvar
        )));
    }
    for j in 0..species {
        let j_var = nvar_hydro + j;
        // Upstream `em1`/`e00`/`ep1` return silently when `j > nvar`
        // (`star/private/star_utils.f90:3045, 3097, 3146`).
        if j_var >= sys.nvar {
            continue;
        }
        if k > 0 {
            sys.add_partial(k, i_eqn, k - 1, j_var, dxam1[j]);
        }
        sys.add_partial(k, i_eqn, k, j_var, dxa00[j]);
        if k + 1 < nz {
            sys.add_partial(k, i_eqn, k + 1, j_var, dxap1[j]);
        } else if dxap1[j].abs() >= 1.0e-250 {
            return Err(StarError::InvalidInput(format!(
                "save_eqn_dxa_partials: non-zero dxap1[{j}]={} at innermost \
                 zone k={k} (star/private/star_utils.f90:3157; #169, #1323)",
                dxap1[j]
            )));
        }
    }
    Ok(())
}

/// Computes local effective optical depth `tau_eff` at 0-based face `k`
/// (`tau_eff` in `star/private/star_utils.f90:1750-1768`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k >= model.nz` or model arrays
/// are shorter than `model.nz`.
pub fn tau_eff(model: &StarModel, k: usize) -> Result<f64, StarError> {
    let nz = model.nz;
    if k >= nz
        || model.tau.len() < nz
        || model.cgrav.len() < nz
        || model.dq.len() < nz
        || model.peos.len() < nz
        || model.m_grav.len() < nz
        || model.r.len() < nz
        || model.opacity.len() < nz
        || model.lum.len() < nz
    {
        return Err(StarError::InvalidInput(format!(
            "tau_eff: zone {k} out of bounds for nz={nz} \
             (star/private/star_utils.f90:1750-1768; #169)"
        )));
    }
    if k == 0 {
        return Ok(model.tau[0]);
    }
    if model.cgrav[k] <= 0.0 {
        return Ok(0.0);
    }
    let peos = (model.dq[k - 1] * model.peos[k]
        + model.dq[k] * model.peos[k - 1])
        / (model.dq[k - 1] + model.dq[k]);
    let g = model.cgrav[k] * model.m_grav[k] / (model.r[k] * model.r[k]);
    let pextra_factor = model.controls.pextra_factor;
    Ok(model.opacity[k]
        * (peos / g
            - pextra_factor * (model.lum[k] / model.m_grav[k])
                / (6.0 * PI * CLIGHT * model.cgrav[k])))
}

/// Applies mass-conserving SNEC-style boxcar abundance smoothing over cells
/// with mass in `[min_mass, max_mass]` ($M_\odot$) with nominal boxcar width
/// `boxcar_nominal_mass` ($M_\odot$) for `number_iterations` passes
/// (`do_boxcar_mixing` in `star/private/star_utils.f90:1983-2026`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `model.nz == 0` when
/// `number_iterations > 0` or mesh/composition arrays are short (`#169`).
pub fn do_boxcar_mixing(
    model: &mut StarModel,
    min_mass: f64,
    max_mass: f64,
    boxcar_nominal_mass: f64,
    number_iterations: usize,
) -> Result<(), StarError> {
    let nz = model.nz;
    let species = model.species;
    if number_iterations == 0 {
        model.aux.need_to_setvars = true;
        return Ok(());
    }
    if nz == 0
        || model.m.len() < nz
        || model.dm.len() < nz
        || model.xa.len() < nz * species
    {
        return Err(StarError::InvalidInput(String::from(
            "do_boxcar_mixing: model arrays empty or shorter than nz \
             (star/private/star_utils.f90:1983-2026; #169)",
        )));
    }
    let target_mass = boxcar_nominal_mass * M_SUN;
    let min_m = min_mass * M_SUN;
    let max_m = max_mass * M_SUN;

    for _iter in 0..number_iterations {
        for k_inner in (0..nz).rev() {
            if model.m[k_inner] < min_m {
                continue;
            }
            let mut dm_sum = 0.0_f64;
            let mut k_outer = 0_usize;
            for k in (0..=k_inner).rev() {
                dm_sum += model.dm[k];
                if dm_sum > target_mass {
                    k_outer = k;
                    break;
                }
            }
            if model.m[k_outer] > max_m {
                continue;
            }
            let actual_mass = dm_sum;
            for j in 0..species {
                let mut xa = 0.0_f64;
                for k in k_outer..=k_inner {
                    xa += model.xa[k * species + j] * model.dm[k];
                }
                // `star/private/star_utils.f90:2019`: x86 arithmetic NaN -> `0xFFF8000000000000`.
                let avg = spyres_math::f_div_mesa(xa, dm_sum);
                for k in k_outer..=k_inner {
                    model.xa[k * species + j] = avg;
                }
            }
            if actual_mass < target_mass {
                break;
            }
        }
    }
    model.aux.need_to_setvars = true;
    Ok(())
}

/// Returns radiative luminosity `L(k) - get_Lconv(k)` ($\mathrm{erg\,s^{-1}}$)
/// at 0-based face `k` (`get_Lrad` in `star/private/star_utils.f90:2078-2082`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k >= model.nz` or arrays are short.
pub fn get_lrad(model: &StarModel, k: usize) -> Result<f64, StarError> {
    if k >= model.nz || model.lum.len() < model.nz {
        return Err(StarError::InvalidInput(format!(
            "get_Lrad: zone {k} out of bounds for nz={} (#169)",
            model.nz
        )));
    }
    Ok(model.lum[k] - get_lconv(model, k)?)
}

/// Returns convective luminosity ($\mathrm{erg\,s^{-1}}$) at 0-based face `k`
/// (`get_Lconv` in `star/private/star_utils.f90:2085-2097`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k >= model.nz` or the active
/// `lc_rsp` / `l_conv` vector is shorter than `model.nz`.
pub fn get_lconv(model: &StarModel, k: usize) -> Result<f64, StarError> {
    if k >= model.nz {
        return Err(StarError::InvalidInput(format!(
            "get_Lconv: zone {k} out of bounds for nz={} (#169)",
            model.nz
        )));
    }
    if k == 0 {
        return Ok(0.0);
    }
    if model.controls.rsp2_flag || model.controls.rsp_flag {
        model.aux.rsp.lc_rsp.get(k).copied().ok_or_else(|| {
            StarError::InvalidInput(format!(
                "get_Lconv: rsp.lc_rsp len {} <= {k} (#169)",
                model.aux.rsp.lc_rsp.len()
            ))
        })
    } else {
        model.aux.mixing.l_conv.get(k).copied().ok_or_else(|| {
            StarError::InvalidInput(format!(
                "get_Lconv: mixing.l_conv len {} <= {k} (#169)",
                model.aux.mixing.l_conv.len()
            ))
        })
    }
}

/// Returns radiative advection luminosity $4 \pi r_{\mathrm{mid}}^2 v a T^4$
/// ($\mathrm{erg\,s^{-1}}$) at 0-based cell `k`
/// (`get_Ladv` in `star/private/star_utils.f90:2100-2115`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k >= model.nz` or arrays are short.
pub fn get_ladv(model: &StarModel, k: usize) -> Result<f64, StarError> {
    let nz = model.nz;
    if k >= nz || model.t.len() < nz || model.rmid.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "get_Ladv: zone {k} out of bounds for nz={nz} (#169)"
        )));
    }
    let t = model.t[k];
    let erad = CRAD * t * t * t * t;
    let v = if model.controls.u_flag {
        *model.u.get(k).ok_or_else(|| {
            StarError::InvalidInput(format!(
                "get_Ladv: u len {} <= {k} (#169)",
                model.u.len()
            ))
        })?
    } else if model.controls.v_flag {
        *model.v.get(k).ok_or_else(|| {
            StarError::InvalidInput(format!(
                "get_Ladv: v len {} <= {k} (#169)",
                model.v.len()
            ))
        })?
    } else {
        0.0
    };
    let r = model.rmid[k];
    Ok(PI4 * r * r * v * erad)
}

/// Integrates `profile` from the surface over mass `delta_m` (`g`) using cell
/// masses `premesh_dm`, splitting the boundary cell linearly
/// (`eval_deltaM_total_from_profile` in `star/private/star_utils.f90:2373-2394`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `profile.len() < premesh_dm.len()`
/// (`#169`).
pub fn eval_deltam_total_from_profile(
    delta_m: f64,
    premesh_dm: &[f64],
    profile: &[f64],
) -> Result<f64, StarError> {
    if profile.len() < premesh_dm.len() {
        return Err(StarError::InvalidInput(format!(
            "eval_deltaM_total_from_profile: profile len {} < premesh_dm len {} \
             (star/private/star_utils.f90:2373-2394; #169)",
            profile.len(),
            premesh_dm.len()
        )));
    }
    let mut total = 0.0_f64;
    let mut sum_dm = 0.0_f64;
    for k in 0..premesh_dm.len() {
        if sum_dm >= delta_m {
            break;
        }
        let dm = premesh_dm[k];
        if sum_dm + dm > delta_m {
            let f = (delta_m - sum_dm) / dm;
            total += f * profile[k];
            break;
        }
        total += profile[k];
        sum_dm += dm;
    }
    Ok(total)
}

/// Accumulates `cell_specific_total_energy(k) * dm(k)` into `arr` either
/// inward (`direction = 1`) or outward (`direction = -1`)
/// (`eval_integrated_total_energy_profile` in
/// `star/private/star_utils.f90:2413-2437`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `direction` is neither `1` nor `-1`
/// (`star_utils.f90:2427-2430`), `model.nz == 0`, or `arr`/`dm` are short
/// (`#169`).
pub fn eval_integrated_total_energy_profile(
    model: &StarModel,
    arr: &mut [f64],
    direction: i32,
) -> Result<(), StarError> {
    let nz = model.nz;
    if direction != 1 && direction != -1 {
        return Err(StarError::InvalidInput(format!(
            "eval_integrated_total_energy_profile: invalid direction {direction} \
             (expected 1 or -1; star/private/star_utils.f90:2427-2430)"
        )));
    }
    if nz == 0 || arr.len() < nz || model.dm.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "eval_integrated_total_energy_profile: nz={nz}, arr len {}, dm len {} \
             (star/private/star_utils.f90:2432-2435; #169)",
            arr.len(),
            model.dm.len()
        )));
    }
    if direction == 1 {
        arr[0] = cell_specific_total_energy(model, 0) * model.dm[0];
        for k in 1..nz {
            arr[k] =
                arr[k - 1] + cell_specific_total_energy(model, k) * model.dm[k];
        }
    } else {
        arr[nz - 1] =
            cell_specific_total_energy(model, nz - 1) * model.dm[nz - 1];
        for k in (0..(nz - 1)).rev() {
            arr[k] =
                arr[k + 1] + cell_specific_total_energy(model, k) * model.dm[k];
        }
    }
    Ok(())
}

/// Integrates total energy ($\mathrm{erg}$) across 0-based inclusive cell range
/// `klo..=khi` (`eval_cell_section_total_energy` in
/// `star/private/star_utils.f90:2563-2579`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `klo > khi` or `khi >= model.nz`.
pub fn eval_cell_section_total_energy(
    model: &StarModel,
    klo: usize,
    khi: usize,
) -> Result<f64, StarError> {
    if model.nz == 0 || klo > khi || khi >= model.nz {
        return Err(StarError::InvalidInput(format!(
            "eval_cell_section_total_energy: invalid range {klo}..={khi} for \
             nz={} (star/private/star_utils.f90:2563-2579; #169)",
            model.nz
        )));
    }
    let (_, (_, _, _, _, _, sum_total)) = eval_delta_m_total_energy_integrals(
        model,
        klo,
        khi + 1,
        model.mstar,
        false,
    );
    Ok(sum_total)
}

/// Output tuple from [`eval_total_energy_integrals_and_profile`]:
/// `(profile, internal, gravitational, kinetic, rotational, turbulent, total)`.
pub type TotalEnergyProfileIntegrals = (Vec<f64>, f64, f64, f64, f64, f64, f64);

/// Evaluates full-star energy component integrals and radial cumulative energy
/// profile (`eval_total_energy_integrals_and_profile` in
/// `star/private/star_utils.f90:2602-2618`).
#[must_use]
pub fn eval_total_energy_integrals_and_profile(
    model: &StarModel,
) -> TotalEnergyProfileIntegrals {
    let (profile, (ie, pe, ke, rot, turb, tot)) =
        eval_delta_m_total_energy_integrals(
            model,
            0,
            model.nz,
            model.mstar,
            true,
        );
    (profile, ie, pe, ke, rot, turb, tot)
}

/// Integrates total energy from the surface (`0`) down to 0-based cell `k`
/// inclusive (`get_total_energy_integral` in
/// `star/private/star_utils.f90:2621-2637`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k >= model.nz`.
pub fn get_total_energy_integral(
    model: &StarModel,
    k: usize,
) -> Result<f64, StarError> {
    eval_cell_section_total_energy(model, 0, k)
}

/// Integrates total energy from 0-based cell `k` inward to `model.nz - 1`
/// inclusive (`get_total_energy_integral_outward` in
/// `star/private/star_utils.f90:2640-2656`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k >= model.nz`.
pub fn get_total_energy_integral_outward(
    model: &StarModel,
    k: usize,
) -> Result<f64, StarError> {
    if model.nz == 0 || k >= model.nz {
        return Err(StarError::InvalidInput(format!(
            "get_total_energy_integral_outward: zone {k} out of bounds for \
             nz={} (star/private/star_utils.f90:2640-2656; #169)",
            model.nz
        )));
    }
    eval_cell_section_total_energy(model, k, model.nz - 1)
}

/// Computes $\log_{10}(n_j / n_e)$ for 0-based species `j` at 0-based zone `k`
/// following Thoul et al. (1994)
/// (`get_log_concentration` in `star/private/star_utils.f90:2659-2678`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `j >= model.species`, `k >= model.nz`,
/// `xa` is short, or a nonzero `chem_id` is missing from [`NuclideCatalog`]
/// (`#169`).
pub fn get_log_concentration(
    model: &StarModel,
    j: usize,
    k: usize,
) -> Result<f64, StarError> {
    let nz = model.nz;
    let species = model.species;
    if j >= species
        || k >= nz
        || model.chem_id.len() < species
        || model.xa.len() < nz * species
    {
        return Err(StarError::InvalidInput(format!(
            "get_log_concentration: invalid indices j={j}/species={species}, \
             k={k}/nz={nz} (star/private/star_utils.f90:2659-2678; #169)"
        )));
    }
    if model.chem_id[j] == 0 {
        return Ok(-1.0e99);
    }
    let cat = NuclideCatalog::builtin_ref();
    let mut tmp = 0.0_f64;
    for i in 0..species {
        let cid = model.chem_id[i];
        let nuc = cat.get_by_id(cid).ok_or_else(|| {
            StarError::InvalidInput(format!(
                "get_log_concentration: unknown chem_id {cid} (#169)"
            ))
        })?;
        tmp +=
            (nuc.z as f64) * model.xa[k * species + i] / (nuc.z_plus_n as f64);
    }
    let cid_j = model.chem_id[j];
    let nuc_j = cat.get_by_id(cid_j).ok_or_else(|| {
        StarError::InvalidInput(format!(
            "get_log_concentration: unknown chem_id {cid_j} (#169)"
        ))
    })?;
    let c = (model.xa[k * species + j] / (nuc_j.z_plus_n as f64)) / tmp;
    Ok(safe_log10(c))
}

/// Evaluates the Joss, Salpeter & Ostriker (1973) density-inversion threshold
/// $\phi = [1 + (P_{\mathrm{gas}} / (4 P_{\mathrm{rad}})) \, \partial \ln P_{\mathrm{gas}} / \partial \ln T]^{-1}$
/// at 0-based cell `k`
/// (`get_phi_Joss` in `star/private/star_utils.f90:2681-2687`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k >= model.nz` or EOS arrays are
/// shorter than `model.nz`.
pub fn get_phi_joss(model: &StarModel, k: usize) -> Result<f64, StarError> {
    let nz = model.nz;
    if k >= nz
        || model.pgas.len() < nz
        || model.prad.len() < nz
        || model.eos_d_dlnt.len() < nz
    {
        return Err(StarError::InvalidInput(format!(
            "get_phi_Joss: zone {k} out of bounds for nz={nz} \
             (star/private/star_utils.f90:2681-2687; #169)"
        )));
    }
    Ok(1.0
        / (1.0
            + (model.pgas[k] / (4.0 * model.prad[k]))
                * model.eos_d_dlnt[k][I_LN_PGAS]))
}

/// Builds the 1-based upstream `nameofvar` and `nameofequ` slices matching
/// `set_var_info` + `set_chem_names` (`star/private/alloc.f90:2312-2459`).
#[must_use]
pub fn model_var_and_equ_names(
    model: &StarModel,
) -> (Vec<String>, Vec<String>) {
    let mut vars: Vec<String> = Vec::new();
    let mut equs: Vec<String> = Vec::new();
    let c = &model.controls;
    let has_vel = c.v_flag || c.u_flag;

    vars.push(String::from("lnd"));
    vars.push(String::from("lnT"));
    vars.push(String::from("lnR"));
    if !c.rsp_flag {
        vars.push(String::from("L"));
    }
    if has_vel {
        equs.push(String::from("dlnd_dt"));
        equs.push(String::from("dlnE_dt"));
        if c.rsp_flag {
            equs.push(String::from("dlnR_dt"));
        } else {
            equs.push(String::from("dlnR_dt"));
            equs.push(String::from("equL"));
        }
    } else {
        equs.push(String::from("equL"));
        equs.push(String::from("dv_dt"));
        equs.push(String::from("dlnd_dt"));
        if !c.rsp_flag {
            equs.push(String::from("dlnE_dt"));
        }
    }

    if c.v_flag {
        vars.push(String::from("v"));
        equs.push(String::from("dv_dt"));
    }
    if c.u_flag {
        vars.push(String::from("u"));
        equs.push(String::from("du_dt"));
    }
    if c.rti_flag {
        vars.push(String::from("alpha_RTI"));
        equs.push(String::from("dalpha_RTI_dt"));
    }
    if c.rsp_flag {
        vars.push(String::from("etrb_RSP"));
        equs.push(String::from("dEt_RSP_dt"));
        vars.push(String::from("erad_RSP"));
        equs.push(String::from("derad_RSP_dt"));
        vars.push(String::from("Fr_RSP"));
        equs.push(String::from("dFr_RSP_dt"));
    }
    if c.rsp2_flag {
        vars.push(String::from("w"));
        equs.push(String::from("detrb_dt"));
        vars.push(String::from("Hp"));
        equs.push(String::from("equ_Hp"));
    }
    if c.w_div_wc_flag {
        vars.push(String::from("w_div_wc"));
        equs.push(String::from("equ_w_div_wc"));
    }
    // `j_rot` follows `w_div_wc` (`star/private/alloc.f90:2365-2369`,
    // names at `:2413` and `:2429`).
    if c.j_rot_flag {
        vars.push(String::from("j_rot"));
        equs.push(String::from("dj_rot_dt"));
    }
    for name in &model.iso_names {
        vars.push(name.clone());
        equs.push(format!("equ_{name}"));
    }
    (vars, equs)
}

/// Returns the 1-based slot index of `namestr` in `nameofvar`, or `0` if not
/// present (`lookup_nameofvar` in `star/private/star_utils.f90:2724-2735`).
#[must_use]
pub fn lookup_nameofvar(model: &StarModel, namestr: &str) -> usize {
    let (vars, _) = model_var_and_equ_names(model);
    vars.iter()
        .position(|v| v == namestr)
        .map_or(0, |idx| idx + 1)
}

/// Returns the 1-based slot index of `namestr` in `nameofequ`, or `0` if not
/// present (`lookup_nameofequ` in `star/private/star_utils.f90:2738-2749`).
#[must_use]
pub fn lookup_nameofequ(model: &StarModel, namestr: &str) -> usize {
    let (_, equs) = model_var_and_equ_names(model);
    equs.iter()
        .position(|e| e == namestr)
        .map_or(0, |idx| idx + 1)
}

/// Computes the QHSE timescale $|\Delta v| / (G M_{\mathrm{grav}} / r^2)$
/// ($\mathrm{s}$) at 0-based face `k`
/// (`QHSE_time_scale` in `star/private/star_utils.f90:3754-3766`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k >= model.nz` or velocity/gravity
/// arrays are shorter than `model.nz`.
pub fn qhse_time_scale(model: &StarModel, k: usize) -> Result<f64, StarError> {
    let nz = model.nz;
    if k >= nz
        || model.cgrav.len() < nz
        || model.m_grav.len() < nz
        || model.r.len() < nz
    {
        return Err(StarError::InvalidInput(format!(
            "QHSE_time_scale: zone {k} out of bounds for nz={nz} (#169)"
        )));
    }
    let abs_dv = if model.controls.v_flag {
        if model.v.len() < nz || model.v_start.len() < nz {
            return Err(StarError::InvalidInput(String::from(
                "QHSE_time_scale: v or v_start shorter than nz (#169)",
            )));
        }
        (model.v[k] - model.v_start[k]).abs()
    } else if model.controls.u_flag {
        if model.aux.u_face_ad.len() < nz || model.aux.u_face_start.len() < nz {
            return Err(StarError::InvalidInput(String::from(
                "QHSE_time_scale: u_face_ad or u_face_start shorter than nz (#169)",
            )));
        }
        (model.aux.u_face_ad[k].val - model.aux.u_face_start[k]).abs()
    } else {
        0.0
    };
    Ok(abs_dv / (model.cgrav[k] * model.m_grav[k] / pow2(model.r[k])))
}

/// Computes the nuclear burning timescale $c_P T / \max(10^{-10}, |\epsilon_{\mathrm{nuc}}|)$
/// ($\mathrm{s}$) at 0-based cell `k`
/// (`eps_nuc_time_scale` in `star/private/star_utils.f90:3769-3773`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k >= model.nz` or arrays are short.
pub fn eps_nuc_time_scale(
    model: &StarModel,
    k: usize,
) -> Result<f64, StarError> {
    let nz = model.nz;
    if k >= nz
        || model.cp.len() < nz
        || model.t.len() < nz
        || model.eps_nuc.len() < nz
    {
        return Err(StarError::InvalidInput(format!(
            "eps_nuc_time_scale: zone {k} out of bounds for nz={nz} (#169)"
        )));
    }
    Ok(model.cp[k] * model.t[k] / f_max_mesa(1.0e-10, model.eps_nuc[k].abs()))
}

/// Computes the radiative thermal diffusion timescale $H_P^2 / \chi_{\mathrm{rad}}$
/// ($\mathrm{s}$) at 0-based zone `k`
/// (`cooling_time_scale` in `star/private/star_utils.f90:3776-3782`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k >= model.nz` or arrays are short.
pub fn cooling_time_scale(
    model: &StarModel,
    k: usize,
) -> Result<f64, StarError> {
    let nz = model.nz;
    if k >= nz
        || model.t.len() < nz
        || model.opacity.len() < nz
        || model.rho.len() < nz
        || model.cp.len() < nz
        || model.scale_height.len() < nz
    {
        return Err(StarError::InvalidInput(format!(
            "cooling_time_scale: zone {k} out of bounds for nz={nz} (#169)"
        )));
    }
    let thermal_conductivity = (4.0 * CRAD * CLIGHT * pow3(model.t[k]))
        / (3.0 * model.opacity[k] * model.rho[k] * model.cp[k]);
    Ok(pow2(model.scale_height[k]) / thermal_conductivity)
}

/// Returns `x / y` when `|y| >= limit` (default `1e-20`), or zero when
/// `|y| < limit` (`safe_div` in `star/private/star_utils.f90:4092-4109`).
#[must_use]
pub fn safe_div(
    x: StarAdOrder1,
    y: StarAdOrder1,
    lim: Option<f64>,
) -> StarAdOrder1 {
    let limit = lim.unwrap_or(1.0e-20);
    if y.val.abs() < limit {
        StarAdOrder1::ZERO
    } else {
        x / y
    }
}

/// Zeroes `alpha_RTI` and `xh(i_alpha_RTI, :)` when `u_flag` is active,
/// flagging `need_to_setvars = true`
/// (`set_zero_alpha_RTI` in `star/private/star_utils.f90:4135-4147`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `model.controls.u_flag` is true and
/// `i_alpha_rti` is unset or `xh`/`alpha_rti`/`alpha_rti_xh` are shorter than
/// required for `model.nz` (`#169`).
pub fn set_zero_alpha_rti(model: &mut StarModel) -> Result<(), StarError> {
    if !model.controls.u_flag {
        return Ok(());
    }
    let nz = model.nz;
    let nvar = model.layout.nvar_hydro;
    let ia = model.layout.i_alpha_rti.ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "set_zero_alpha_RTI: i_alpha_rti is None while u_flag is true \
             (star/private/star_utils.f90:4144; #169)",
        ))
    })?;
    if ia >= nvar || model.xh.len() < nz * nvar {
        return Err(StarError::InvalidInput(format!(
            "set_zero_alpha_RTI: model.xh len {} < nz*nvar ({nz}*{nvar}) or \
             ia={ia} >= nvar (star/private/star_utils.f90:4144; #169)",
            model.xh.len()
        )));
    }
    if model.aux.alpha_rti.len() < nz || model.aux.alpha_rti_xh.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "set_zero_alpha_RTI: alpha_rti/alpha_rti_xh shorter than nz={nz} \
             (star/private/star_utils.f90:4145; #169)",
        )));
    }
    for k in 0..nz {
        model.xh[k * nvar + ia] = 0.0;
    }
    model.aux.alpha_rti[..nz].fill(0.0);
    model.aux.alpha_rti_xh[..nz].fill(0.0);
    model.aux.need_to_setvars = true;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};

    fn sample_model(nz: usize) -> StarModel {
        let cat = NuclideCatalog::builtin_ref();
        let chem_id = vec![
            cat.get_nuclide_index("h1").expect("h1"),
            cat.get_nuclide_index("he4").expect("he4"),
        ];
        let mut ctrl = StarControls {
            u_flag: true,
            ..Default::default()
        };
        ctrl.rti_flag = true;
        let mut m =
            StarModel::new(nz, chem_id, StarJobControls::default(), ctrl);
        m.mstar = 2.0 * M_SUN;
        m.xmstar = m.mstar;
        let dq = 1.0 / (nz as f64);
        for k in 0..nz {
            m.dq[k] = dq;
            m.q[k] = 1.0 - (k as f64) * dq;
            m.dm[k] = dq * m.mstar;
            m.m[k] = m.q[k] * m.mstar;
            m.m_grav[k] = m.m[k];
            m.cgrav[k] = spyres_const::STANDARD_CGRAV;
            m.r[k] = 7.0e10 * (1.0 - 0.5 * (k as f64) / (nz as f64));
            m.rmid[k] = m.r[k] * 0.99;
            m.t[k] = 1.0e6 * (1.0 + k as f64);
            m.ln_t[k] = spyres_math::log(m.t[k]);
            m.rho[k] = 1.0e-3 * (1.0 + k as f64);
            m.lnd[k] = spyres_math::log(m.rho[k]);
            m.peos[k] = 1.0e12;
            m.pgas[k] = 9.0e11;
            m.prad[k] = 1.0e11;
            m.cp[k] = 2.0e8;
            m.opacity[k] = 0.5;
            m.scale_height[k] = 1.0e9;
            m.lum[k] = 3.8e33;
            m.energy[k] = 1.0e14;
            m.eps_nuc[k] = 10.0;
            m.xa[k * 2] = 0.7 - 0.02 * (k as f64);
            m.xa[k * 2 + 1] = 0.3 + 0.02 * (k as f64);
            m.aux.mixing.l_conv[k] = 1.0e33;
            m.aux.alpha_rti[k] = 0.5;
            m.aux.alpha_rti_xh[k] = 0.5;
            m.eos_d_dlnt[k][I_LN_PGAS] = 1.0;
        }
        m.tau_base = 2.0 / 3.0;
        m.pack_xh();
        m
    }

    #[test]
    fn grid_and_smooth_and_boxcar_smoke() {
        let mut m = sample_model(8);
        let mut visited = Vec::new();
        foreach_cell(&mut m, 1, 3, true, &mut |_s, k| {
            visited.push(k);
            Ok(())
        })
        .expect("foreach_cell interior");
        assert_eq!(visited, vec![1, 2, 3]);
        assert!(foreach_cell(&mut m, 9, 9, false, &mut |_, _| Ok(())).is_err());

        // Interior smoothing works; boundary nz-1 hits #169 guard.
        let before = m.xa[2 * 2];
        smooth_abundances(&mut m, 1, 1, 4).expect("interior smooth");
        assert!((m.xa[2 * 2] - before).abs() < 1.0e-15);
        assert!(smooth_abundances(&mut m, 1, 0, 7).is_err());

        // Mass-conserving boxcar mixing preserves total H1 mass.
        let h1_before: f64 = (0..8).map(|k| m.dm[k] * m.xa[k * 2]).sum::<f64>();
        do_boxcar_mixing(&mut m, 0.2, 1.8, 0.5, 2).expect("boxcar");
        let h1_after: f64 = (0..8).map(|k| m.dm[k] * m.xa[k * 2]).sum::<f64>();
        assert!((h1_before - h1_after).abs() / h1_before < 1.0e-12);
    }

    #[test]
    fn micro_energy_timescale_and_lookup_smoke() {
        let mut m = sample_model(6);
        let t1 = get_t_from_xh(&m, 1, None).expect("get_t_from_xh");
        assert!((t1 - m.t[1]).abs() < 1.0e-8);

        let x_interp =
            interp_xa_to_pt(&m.xa, 2, 1, 3, 6, &m.dq, "smoke").expect("interp");
        assert!((0.0..=1.0).contains(&x_interp));
        assert_eq!(
            interp_xa_to_pt(&m.xa, 2, 0, 3, 6, &m.dq, "zero").expect("zero"),
            0.0
        );

        let cell = find_cell_for_mass(&m, m.m[2] - 1.0).expect("find cell");
        assert_eq!(cell, 2);

        let tau = get_tau_at_r(&m, m.r[0]).expect("get_tau_at_r");
        assert!((tau - m.controls.tau_factor * m.tau_base).abs() < 1.0e-14);
        assert!(tau_eff(&m, 2).expect("tau_eff") > 0.0);

        assert_eq!(get_lconv(&m, 0).expect("surf"), 0.0);
        assert!((get_lrad(&m, 1).expect("lrad") - 2.8e33).abs() < 1.0e20);
        assert!((get_ladv(&m, 1).expect("ladv")).is_finite());

        let dm_tot =
            eval_deltam_total_from_profile(0.5 * m.mstar, &m.dm, &m.dm)
                .expect("deltam profile");
        assert!((dm_tot - 0.5 * m.mstar).abs() / m.mstar < 1.0e-12);

        let mut prof = vec![0.0; 6];
        eval_integrated_total_energy_profile(&m, &mut prof, 1).expect("inward");
        assert!(eval_integrated_total_energy_profile(&m, &mut prof, 0).is_err());
        let sec_e = eval_cell_section_total_energy(&m, 0, 5).expect("section");
        let (_, _, _, _, _, _, tot_e) =
            eval_total_energy_integrals_and_profile(&m);
        assert!((sec_e - tot_e).abs() <= 1.0e-12 * tot_e.abs().max(1.0));
        let e_in = get_total_energy_integral(&m, 5).expect("e_in");
        let e_out = get_total_energy_integral_outward(&m, 0).expect("e_out");
        assert!((e_in - e_out).abs() <= 1.0e-12 * e_in.abs().max(1.0));

        assert!(get_log_concentration(&m, 0, 0).expect("log_c").is_finite());
        assert!(get_phi_joss(&m, 0).expect("phi_joss") > 0.0);
        assert_eq!(lookup_nameofvar(&m, "lnd"), 1);
        assert_eq!(lookup_nameofequ(&m, "equ_h1"), m.layout.nvar_hydro + 1);
        assert_eq!(lookup_nameofequ(&m, "du_dt"), m.layout.i_u.unwrap() + 1);
        // `j_rot` and `dj_rot_dt` share the slot after the last variable
        // assigned before it; `sample_model` sets `u_flag` and `RTI_flag` only,
        // so that is `alpha_RTI` (`star/private/alloc.f90:2330, 2336, 2366,
        // 2395`).
        let mut mj = m.clone();
        mj.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.j_rot_flag = true;
        }).unwrap();
        assert_eq!(
            lookup_nameofvar(&mj, "j_rot"),
            lookup_nameofvar(&mj, "alpha_RTI") + 1
        );
        assert_eq!(
            lookup_nameofequ(&mj, "dj_rot_dt"),
            lookup_nameofvar(&mj, "j_rot")
        );
        assert_eq!(lookup_nameofvar(&m, "j_rot"), 0);

        assert!(qhse_time_scale(&m, 1).expect("qhse") >= 0.0);
        assert!(eps_nuc_time_scale(&m, 1).expect("epsnuc") > 0.0);
        assert!(cooling_time_scale(&m, 1).expect("cool") > 0.0);

        let y_small = StarAdOrder1 {
            val: 1.0e-25,
            d1: [0.0; crate::state::star_ad::NUM_STAR_AD_VARS],
        };
        let num = StarAdOrder1 {
            val: 2.0,
            d1: [0.0; crate::state::star_ad::NUM_STAR_AD_VARS],
        };
        assert_eq!(safe_div(num, y_small, None).val, 0.0);

        let mut sys = HenyeySystem::new(
            6,
            m.layout.nvar_total,
            vec![1.0; 6 * m.layout.nvar_total],
        );
        save_eqn_dxa_partials(
            &m,
            &mut sys,
            1,
            0,
            2,
            &[1.0, 2.0],
            &[3.0, 4.0],
            &[5.0, 6.0],
            "smoke",
        )
        .expect("save partials");

        reset_epsnuc_vectors(&mut m).expect("reset_epsnuc_vectors");
        assert_eq!(m.eps_nuc[0], 0.0);
        set_zero_alpha_rti(&mut m).expect("set_zero_alpha_rti");
        assert_eq!(m.aux.alpha_rti[0], 0.0);
    }

    #[test]
    fn smooth_abundances_runs_right_boundary_even_when_klo_gt_khi() {
        let h1 = NuclideCatalog::builtin_ref()
            .get_nuclide_index("h1")
            .expect("h1");
        let mut m = StarModel::new(
            2,
            vec![h1],
            StarJobControls::default(),
            StarControls::default(),
        );
        m.dq = vec![0.5, 0.5];
        m.xa = vec![0.2, 0.8];
        smooth_abundances(&mut m, 1, 2, 1)
            .expect("right-boundary branch executes when khi + 1 == nz");
        assert_eq!(m.xa[0], 0.2);
        assert!((m.xa[1] - 0.8).abs() > 1.0e-12);
    }

    #[test]
    fn reset_epsnuc_and_zero_alpha_rti_reject_short_arrays() {
        let h1 = NuclideCatalog::builtin_ref()
            .get_nuclide_index("h1")
            .expect("h1");
        let ctrl = StarControls {
            u_flag: true,
            ..StarControls::default()
        };
        let mut m1 = StarModel::new(
            2,
            vec![h1],
            StarJobControls::default(),
            ctrl.clone(),
        );
        m1.eps_nuc.pop();
        assert!(reset_epsnuc_vectors(&mut m1).is_err());

        let mut m_unset = StarModel::new(
            2,
            vec![h1],
            StarJobControls::default(),
            ctrl.clone(),
        );
        assert!(m_unset.layout.i_alpha_rti.is_none());
        assert!(set_zero_alpha_rti(&mut m_unset).is_err());

        let ctrl_rti = StarControls {
            rti_flag: true,
            ..ctrl
        };
        let mut m2 =
            StarModel::new(2, vec![h1], StarJobControls::default(), ctrl_rti);
        assert!(m2.layout.i_alpha_rti.is_some());
        m2.aux.alpha_rti.pop();
        assert!(set_zero_alpha_rti(&mut m2).is_err());
    }

    #[test]
    fn save_eqn_dxa_partials_skips_oob_var_and_boxcar_allows_zero_dm() {
        let h1 = NuclideCatalog::builtin_ref()
            .get_nuclide_index("h1")
            .expect("h1");
        let mut m = StarModel::new(
            3,
            vec![h1],
            StarJobControls::default(),
            StarControls::default(),
        );
        let nvar_hydro = m.layout.nvar_hydro;
        let mut sys =
            HenyeySystem::new(3, nvar_hydro, vec![1.0; 3 * nvar_hydro]);
        save_eqn_dxa_partials(
            &m,
            &mut sys,
            1,
            0,
            1,
            &[1.0],
            &[2.0],
            &[3.0],
            "test",
        )
        .expect("j_var >= sys.nvar skips species writes per upstream");
        assert!(sys.dblk.iter().all(|&v| v == 0.0));

        m.dm = vec![0.0; 3];
        m.m = vec![0.0; 3];
        m.m_center = 0.0;
        m.xa = vec![0.5; 3];
        do_boxcar_mixing(&mut m, 0.0, 1.0, 1.0, 1)
            .expect("zero dm_sum divides directly per upstream");
        assert!(m.xa.iter().all(|v| v.to_bits() == 0xFFF8_0000_0000_0000));
    }
}
