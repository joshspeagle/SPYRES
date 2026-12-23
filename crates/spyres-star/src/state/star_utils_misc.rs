// SPDX-License-Identifier: GPL-3.0-or-later
//! Small helpers of `star/private/star_utils.f90`: model-number strings
//! (`:329-351`) and `k_for_q` (`:309-326`).

use crate::controls::StarError;
use crate::state::model::StarModel;

/// `get_string_for_model_number(prefix, n, num_digits, num)`
/// (`star/private/star_utils.f90:336-351`): `val = mod(n, 10**num_digits)`;
/// for `val == 0` the list-directed `n`, left-adjusted; otherwise `prefix`
/// followed by `val` in `iD.D` with `D = num_digits` (zero-padded to
/// `num_digits` digits; a negative `val` does not fit and is written as
/// `num_digits` asterisks).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `10**num_digits` is not a
/// default-integer value (`num_digits < 0` gives `0` and `mod(n, 0)`;
/// `num_digits > 9` overflows), which has no defined result (`#169`).
pub fn get_string_for_model_number(
    prefix: &str,
    n: i32,
    num_digits: i32,
) -> Result<String, StarError> {
    let Some(modulus) = u32::try_from(num_digits)
        .ok()
        .and_then(|d| 10_i32.checked_pow(d))
    else {
        return Err(StarError::InvalidInput(format!(
            "get_string_for_model_number: 10**num_digits with num_digits = \
             {num_digits} is not a default integer \
             (star/private/star_utils.f90:344; #169)"
        )));
    };
    // Fortran `mod` takes the sign of `n`, as Rust `%` does.
    let val = n % modulus;
    if val == 0 {
        return Ok(n.to_string());
    }
    let width = usize::try_from(num_digits).unwrap_or(0);
    let field = if val < 0 {
        "*".repeat(width)
    } else {
        format!("{val:0width$}")
    };
    Ok(format!("{}{field}", prefix.trim_end_matches(' ')))
}

/// `get_name_for_restart_file(n, num_digits, num)`
/// (`star/private/star_utils.f90:329-333`):
/// [`get_string_for_model_number`] with prefix `'x'`.
///
/// # Errors
/// As [`get_string_for_model_number`].
pub fn get_name_for_restart_file(
    n: i32,
    num_digits: i32,
) -> Result<String, StarError> {
    get_string_for_model_number("x", n, num_digits)
}

/// `k_for_q(s, q)` (`star/private/star_utils.f90:309-326`): the 1-based cell
/// `k` with `q(k) >= q > q(k) - dq(k)`.
///
/// # Panics
/// For `nz = 0` with `q < 1`, where upstream reads `q(0)`.
#[must_use]
pub fn k_for_q(model: &StarModel, q: f64) -> usize {
    let nz = model.nz;
    if q >= 1.0 {
        return 1;
    } else if q <= model.q[nz - 1] {
        return nz;
    }
    for k in 0..nz - 1 {
        if q > model.q[k + 1] {
            return k + 1;
        }
    }
    nz
}

/// `interp_q(nz2, nvar_hydro, species, qval, xh, xa, q, dq, struct, comp,
/// ierr)` (`star/private/star_utils.f90:1232-1265`): the structure and
/// composition of a model (`nz2` cells; `xh` with `nvar_hydro` and `xa` with
/// `species` values per cell, cell-major) at mass fraction `qval`. At or
/// below the innermost `q` it returns the innermost cell; otherwise the cell
/// `k` that `binary_search(nz2, q, 0, qval)` finds is interpolated linearly
/// with `alfa = (qval - q(k+1))/dq(k)`. Results go to
/// `struct_out(0..nvar_hydro)` and `comp(0..species)`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when the search finds no interior
/// cell or `qval` is not inside it (upstream `ierr = -1`), and for arrays
/// shorter than the counts (reads past them upstream, `#169`).
#[allow(clippy::too_many_arguments)]
pub fn interp_q(
    nz2: usize,
    nvar_hydro: usize,
    species: usize,
    qval: f64,
    xh: &[f64],
    xa: &[f64],
    q: &[f64],
    dq: &[f64],
    struct_out: &mut [f64],
    comp: &mut [f64],
) -> Result<(), StarError> {
    if nz2 == 0
        || q.len() < nz2
        || dq.len() < nz2
        || xh.len() < nz2 * nvar_hydro
        || xa.len() < nz2 * species
        || struct_out.len() < nvar_hydro
        || comp.len() < species
    {
        return Err(StarError::InvalidInput(String::from(
            "interp_q: arrays shorter than nz2, nvar_hydro or species \
             (star/private/star_utils.f90:1232-1265; #169)",
        )));
    }
    let row = |a: &[f64], n: usize, k: usize| -> Vec<f64> {
        a[k * n..k * n + n].to_vec()
    };
    if qval <= q[nz2 - 1] {
        struct_out[..nvar_hydro].copy_from_slice(&row(xh, nvar_hydro, nz2 - 1));
        comp[..species].copy_from_slice(&row(xa, species, nz2 - 1));
        return Ok(());
    }
    let k = spyres_num::search::binary_search_1based(&q[..nz2], qval, 0);
    let bad = || {
        StarError::InvalidInput(format!(
            "interp_q: no cell brackets qval = {qval}, ierr = -1 \
             (star/private/star_utils.f90:1249-1264)"
        ))
    };
    let nz2_i = isize::try_from(nz2).map_err(|_| bad())?;
    if k < 1 || k >= nz2_i {
        return Err(bad());
    }
    let k0 = usize::try_from(k - 1).map_err(|_| bad())?;
    if qval <= q[k0] && qval > q[k0 + 1] {
        let alfa = (qval - q[k0 + 1]) / dq[k0];
        for j in 0..nvar_hydro {
            struct_out[j] = alfa * xh[k0 * nvar_hydro + j]
                + (1.0 - alfa) * xh[(k0 + 1) * nvar_hydro + j];
        }
        for j in 0..species {
            comp[j] = alfa * xa[k0 * species + j]
                + (1.0 - alfa) * xa[(k0 + 1) * species + j];
        }
        return Ok(());
    }
    Err(bad())
}

/// `eval_kh_timescale(G, M, R, L)` (`star/private/star_utils.f90:2890-2897`):
/// the Kelvin-Helmholtz time `0.75*G*M*M/(R*L)` in seconds, `0` for
/// `L <= 0`.
#[must_use]
pub fn eval_kh_timescale(g: f64, m: f64, r: f64, l: f64) -> f64 {
    if l <= 0.0 {
        0.0
    } else {
        0.75 * g * m * m / (r * l)
    }
}

/// `s% net_iso(i)` for nuclide `name`: its 0-based species index, `None` when
/// it is not in the net.
fn net_iso_by_name(model: &StarModel, name: &str) -> Option<usize> {
    let cid =
        spyres_chem::NuclideCatalog::builtin_ref().get_nuclide_index(name)?;
    model.net_iso.get(cid).copied().flatten()
}

/// `get_XYZ(s, xa, X, Y, Z)` (`star/private/star_utils.f90:2029-2043`):
/// `X = h1 + h2` and `Y = he3 + he4` over the species in the net, each
/// clipped to `[0, 1]`, and `Z = 1 - (X + Y)` clipped likewise. The clips
/// follow the object's `maxsd`/`minsd` operand order
/// (`__star_utils_MOD_get_xyz+0xbb..0x634`). Returns `(X, Y, Z)`.
#[must_use]
pub fn get_xyz(model: &StarModel, xa: &[f64]) -> (f64, f64, f64) {
    use spyres_math::{f_max_mesa, f_min_mesa};
    let mut x = 0.0_f64;
    for name in ["h1", "h2"] {
        if let Some(j) = net_iso_by_name(model, name) {
            x += xa[j];
        }
    }
    x = f_min_mesa(f_max_mesa(x, 0.0), 1.0);
    let mut y = 0.0_f64;
    for name in ["he3", "he4"] {
        if let Some(j) = net_iso_by_name(model, name) {
            y += xa[j];
        }
    }
    y = f_min_mesa(f_max_mesa(y, 0.0), 1.0);
    let z = f_min_mesa(f_max_mesa(1.0 - (x + y), 0.0), 1.0);
    (x, y, z)
}

/// `eval_csound(s, k, ierr)` (`star/private/star_utils.f90:370-384`):
/// `cs = sqrt(gamma1*Peos/rho)` in cell `k` (0-based), or `cs = 0` with
/// `ierr = -1` when `cs2 < 0`. Returns `(cs, ierr)`.
#[must_use]
pub fn eval_csound(model: &StarModel, k: usize) -> (f64, i32) {
    let cs2 = model.gamma1[k] * model.peos[k] / model.rho[k];
    if cs2 < 0.0 {
        return (0.0, -1);
    }
    (cs2.sqrt(), 0)
}

/// `get1_lpp(k, nz, dm1, d00, dp1, vm1, v00, vp1, quadratic, monotonic, dbg,
/// c0, c1, c2)` (`star/private/star_utils.f90:3230-3314`): the local
/// piecewise-parabolic (LPP-HARMOD) reconstruction of cell `k` (1-based, of
/// `nz`), `f(dq) = c0 + c1*dq + (c2/2)*dq^2` about the cell midpoint, from
/// the cell widths `dm1`, `d00`, `dp1` and cell averages `vm1`, `v00`, `vp1`.
/// One-sided slopes at the boundary cells; the minmod slope without
/// `quadratic`; with `monotonic`, a reconstruction whose face values leave
/// the neighbouring averages falls back to the smaller one-sided slope.
/// Returns `(c0, c1, c2)`. (`mesh_adjust.f90` has its own `get1_lpp`.)
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn get1_lpp(
    k: usize,
    nz: usize,
    (dm1, d00, dp1): (f64, f64, f64),
    (vm1, v00, vp1): (f64, f64, f64),
    quadratic: bool,
    monotonic: bool,
) -> (f64, f64, f64) {
    let mut c0 = v00;
    let mut c2 = 0.0;
    let c1;
    let sm1;
    let sp1;
    if k == 1 {
        sm1 = 0.0;
        sp1 = (v00 - vp1) / (0.5 * (d00 + dp1));
        c1 = sp1;
    } else if k == nz {
        sp1 = 0.0;
        sm1 = (vm1 - v00) / (0.5 * (dm1 + d00));
        c1 = sm1;
    } else {
        sm1 = (vm1 - v00) / (0.5 * (dm1 + d00));
        sp1 = (v00 - vp1) / (0.5 * (d00 + dp1));
        let sprod = sm1 * sp1;
        if sprod <= 0.0 {
            // At a local minimum or maximum: no slope and no curvature.
            return (c0, 0.0, c2);
        }
        if quadratic {
            // Harmonic mean slope (`star_utils.f90:3266-3273`).
            let h = sprod * 2.0 / (sp1 + sm1);
            c2 = if sm1.abs() <= sp1.abs() {
                (sm1 - h) / (2.0 * d00)
            } else {
                (h - sp1) / (2.0 * d00)
            };
            c0 = v00 - c2 * d00 * d00 / 24.0;
            c1 = h;
        } else {
            // Minmod (`star_utils.f90:3258-3264`).
            let s00 = (vm1 - vp1) / (d00 + (dm1 + dp1) / 2.0);
            let mut m = sm1;
            if sm1 * s00 < 0.0 {
                m = 0.0;
            }
            if s00.abs() < m.abs() {
                m = s00;
            }
            if s00 * sp1 < 0.0 {
                m = 0.0;
            }
            if sp1.abs() < m.abs() {
                m = sp1;
            }
            c1 = m;
        }
    }
    if !monotonic {
        return (c0, c1, c2);
    }
    let dhalf = 0.5 * d00;
    let dv1 = c1 * dhalf;
    let dv2 = 0.5 * c2 * dhalf * dhalf;
    let vbdy1 = c0 + dv1 + dv2;
    let vbdy2 = c0 - dv1 + dv2;
    let mut okay = true;
    if k > 1 && (vm1 - vbdy1) * (vbdy1 - v00) < 0.0 {
        okay = false;
    }
    if k < nz && (v00 - vbdy2) * (vbdy2 - vp1) < 0.0 {
        okay = false;
    }
    if okay {
        return (c0, c1, c2);
    }
    let c1 = if k == 1 {
        (v00 - vp1) / (0.5 * (d00 + dp1))
    } else if k == nz {
        (vm1 - v00) / (0.5 * (dm1 + d00))
    } else if sm1.abs() <= sp1.abs() {
        sm1
    } else {
        sp1
    };
    (v00, c1, 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_name_for_restart_file_formats_zero_padded_x_prefix() {
        assert_eq!(get_name_for_restart_file(42, 4).expect("x0042"), "x0042");
        assert_eq!(get_name_for_restart_file(7, 3).expect("x007"), "x007");
    }
}
