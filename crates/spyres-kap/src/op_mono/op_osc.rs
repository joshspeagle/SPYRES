// SPDX-License-Identifier: GPL-3.0-or-later
//! Alternative OP monochromatic Rosseland opacity for pulsation smoothness
//! (`kap/private/op_osc.f`, `kap/private/op_eval.f90::eval_alt_op`,
//! `kap/public/kap_lib.f90::op_mono_alt_get_kap`).
//!
//! Uses a 6x6 subgrid (`0..=5 x 0..=5`) around the target $(\log T, \log n_e)$
//! with Dupret's monotone quadratic derivative estimation (`deriv3`) and
//! bicubic Hermite interpolation (`interp3`), plus Seaton (1993) cubic
//! spline helpers (`DERIV`, `GET`, `INTERP2`).

#![allow(clippy::needless_range_loop)]

use spyres_math::{exp10, log10};

use super::fortran_write::{int, real4};
use super::hu::{
    self, brckr, emit, ff, findux as hu_findux, fint as hu_fint,
    fintp as hu_fintp, ft_fne, itt_of, jh_slot, jnn_of, js_je, screen2, solve,
    unset, unset_findne, I3, JE, JS, NJH,
};
use super::op4stars::{idx3, idx4, Op4Stars, IPE, KZ};
use super::{OpMonoArgs, OpMonoError, OpMonoGetKap};

/// Output from `findne` (`kap/private/op_osc.f:109-214`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AltFindne {
    /// Interpolated $\log_{10} n_e$.
    pub flne: f32,
    /// Derivative $0.25\,(\partial \log_{10} \rho / \partial \log_{10} n_e)_T$.
    pub uy: f32,
    /// Free electrons per atom at $(\log T, \log \rho)$.
    pub epa: f32,
    /// Tabulated $\log_{10} \rho$ stencil around the root (`1:4, 1:4`).
    pub flr: [[f32; 4]; 4],
    /// Clamped upper $j_h$ density index bound (`jhmax`).
    pub jhmax: i32,
}

/// Port of `abund` (`kap/private/op_osc.f:28-61`).
///
/// # Errors
/// Returns [`OpMonoError::Stop`] if `izz` contains an element not in [`KZ`].
pub fn abund(
    nel: usize,
    izz: &[i32; IPE],
    fa: &[f32; IPE],
) -> Result<(f32, [usize; IPE]), OpMonoError> {
    let ab = hu::abund(nel, izz, fa)?;
    Ok((ab.flmu, ab.nkz))
}

/// Port of `xindex` (`kap/private/op_osc.f:63-92`) for 6-point stencil `ih(0:5)`.
///
/// Returns `Ok(None)` matching upstream `ierr = 102` when `flt` is outside
/// `3.5..=8.0`.
#[must_use]
pub fn xindex(flt: f32, i3: i32) -> Option<([i32; 6], f32, [i32; 6])> {
    if flt < 3.5 || flt > 8.0 {
        return None;
    }
    let x = 40.0_f32 * flt / i3 as f32;
    let mut ih2 = x as i32;
    ih2 = ih2.max(140 / i3 + 2);
    ih2 = ih2.min(320 / i3 - 3);
    let mut ih = [0_i32; 6];
    let mut ilab = [0_i32; 6];
    for i in 0..6_usize {
        ih[i] = ih2 + i32::try_from(i).unwrap_or(0) - 2;
        ilab[i] = i3 * ih[i];
    }
    let xi = 2.0_f32 * (x - ih2 as f32) - 1.0_f32;
    Some((ilab, xi, ih))
}

/// Port of `jrange` (`kap/private/op_osc.f:94-107`) over `ih(0:5)`.
///
/// # Errors
/// Returns [`OpMonoError::Unset`] if `ih[i] * i3` falls outside `140..=320`.
pub fn jrange(ih: &[i32; 6], i3: i32) -> Result<(i32, i32), OpMonoError> {
    let mut jhmin = 0_i32;
    let mut jhmax = 1000_i32;
    for &h in ih {
        jhmin = jhmin.max(js_je(&JS, h * i3, "JS")? / i3);
        jhmax = jhmax.min(js_je(&JE, h * i3, "JE")? / i3);
    }
    Ok((jhmin, jhmax))
}

/// Port of `fint` (`kap/private/op_osc.f:475-489`).
#[must_use]
pub fn fint(u: &[f32; 4], r: f32) -> f32 {
    hu_fint(u, r)
}

/// Port of `fintp` (`kap/private/op_osc.f:491-504`).
#[must_use]
pub fn fintp(u: &[f32; 4], r: f32) -> f32 {
    hu_fintp(u, r)
}

/// Port of `findux` (`kap/private/op_osc.f:237-252`).
#[must_use]
pub fn findux(flr: &[[f32; 4]; 4], xi: f32, eta: f32) -> f32 {
    hu_findux(flr, xi, eta)
}

/// Port of `yindex` (`kap/private/op_osc.f:217-235`) for `jh(0:5)`.
#[must_use]
pub fn yindex(jhmin: i32, jhmax: i32, flne: f32, i3: i32) -> ([i32; 6], f32) {
    let y = 4.0_f32 * flne / i3 as f32;
    let mut j = y as i32;
    j = j.max(jhmin + 2);
    j = j.min(jhmax - 3);
    let mut jh = [0_i32; 6];
    for (k, slot) in jh.iter_mut().enumerate() {
        *slot = j + i32::try_from(k).unwrap_or(0) - 2;
    }
    let eta = 2.0_f32 * (y - j as f32) - 1.0_f32;
    (jh, eta)
}

/// Port of `findne` (`kap/private/op_osc.f:109-214`).
///
/// # Errors
/// Returns [`OpMonoError::Ierr`] (`101` for out-of-range density, `10` for
/// failed `solve`), [`OpMonoError::Stop`] when no bracketing `flrh(2, jh)`
/// exists, or [`OpMonoError::Unset`] on unset table reads (`#169, #922`).
#[allow(clippy::too_many_arguments)]
pub fn findne(
    d: &Op4Stars,
    ilab: &[i32; 6],
    fa: &[f32; IPE],
    nel: usize,
    nkz: &[usize; IPE],
    jhmin: i32,
    mut jhmax: i32,
    flrho: f32,
    xi: f32,
    flmu: f32,
    i3: i32,
) -> Result<AltFindne, OpMonoError> {
    let mut efa = [[None::<f32>; NJH]; 6];
    for i in 0..6 {
        let itt = itt_of(d, ilab[i], "op_osc::findne")?;
        let mut jne = d.jn1[itt - 1];
        while jne <= d.jn2[itt - 1] {
            let jnn = jnn_of(d, jne, itt, "op_osc::findne")?;
            let jh = jne / i3;
            let mut efa_temp = 0.0_f32;
            for n in 0..nel {
                efa_temp += d.epatom[idx3(nkz[n], itt, jnn)] * fa[n];
            }
            let s = jh_slot(jh).ok_or_else(|| {
                unset_findne(&format!(
                    "op_osc::findne: efa(:, {jh}) outside 7:118"
                ))
            })?;
            efa[i][s] = Some(efa_temp);
            jne += i3;
        }
    }
    let efa_at = |i: usize, jh: i32| -> Result<f32, OpMonoError> {
        jh_slot(jh).and_then(|s| efa[i][s]).ok_or_else(|| {
            unset_findne(&format!("op_osc::findne: efa({i}, {jh}) read unset"))
        })
    };

    for i in 0..6 {
        let hi = jhmax;
        for jh in jhmin..=hi {
            if efa_at(i, jh)? <= 0.0 {
                jhmax = jhmax.min(jh - 1);
                break;
            }
        }
    }

    let mut flrh = [[None::<f32>; NJH]; 6];
    for jh in jhmin..=jhmax {
        for i in 0..6 {
            let a = flmu + 0.25_f32 * i3 as f32 * jh as f32;
            let v = (f64::from(a) - log10(f64::from(efa_at(i, jh)?))) as f32;
            let s = jh_slot(jh).ok_or_else(|| {
                unset_findne(&format!(
                    "op_osc::findne: flrh(:, {jh}) outside 7:118"
                ))
            })?;
            flrh[i][s] = Some(v);
        }
    }
    let flrh_at = |i: usize, jh: i32| -> Result<f32, OpMonoError> {
        jh_slot(jh).and_then(|s| flrh[i][s]).ok_or_else(|| {
            unset_findne(&format!("op_osc::findne: flrh({i}, {jh}) read unset"))
        })
    };

    let mut flrmin = -1000.0_f32;
    let mut flrmax = 1000.0_f32;
    for i in 0..6 {
        // `kap/private/op_osc.f:171-172` (`op_osc.o:0x3a5a,0x3a9e` SSE max/min).
        let v_min = flrh_at(i, jhmin)?;
        flrmin = if flrmin > v_min { flrmin } else { v_min };
        let v_max = flrh_at(i, jhmax)?;
        flrmax = if flrmax < v_max { flrmax } else { v_max };
    }
    if flrho < flrmin || flrho > flrmax {
        return Err(OpMonoError::Ierr(
            101,
            format!(
                "op_osc::findne: flrho = {flrho} outside {flrmin}..={flrmax}"
            ),
        ));
    }

    let mut jm = None;
    for jh in jhmin..=jhmax {
        // Upstream compares row `flrh(2, jh)` on 0:5 (`ih(2) = ih2`)
        if flrh_at(2, jh)? > flrho {
            jm = Some(jh - 1);
            break;
        }
    }
    let Some(mut jm) = jm else {
        emit(" Interpolations in j for flne");
        emit(&format!(" Not found, i={}", int(6)));
        return Err(OpMonoError::Stop(format!(
            "op_osc::findne: no flrh(2, jh) > flrho = {flrho} (op_osc.f:188-190; #922)"
        )));
    };
    jm = jm.max(jhmin + 1);
    jm = jm.min(jhmax - 2);

    let mut flr = [[0.0_f32; 4]; 4];
    let mut flnei = [0.0_f32; 4];
    let mut uyi = [0.0_f32; 4];
    for i in 0..4 {
        let mut u = [0.0_f32; 4];
        for j in 0..4 {
            let jj = jm + i32::try_from(j).unwrap_or(0) - 1;
            // `flrh(1:4, jm + j - 2)` in 0-based `0..=5` rows (`1..=4`)
            u[j] = flrh_at(i + 1, jj)?;
            flr[i][j] = u[j];
        }
        let Some((zeta, uz)) = solve(&u, flrho) else {
            return Err(OpMonoError::Ierr(
                10,
                String::from(
                    "op_osc::findne: solve did not converge in 10 iterations",
                ),
            ));
        };
        uyi[i] = uz;
        let y = jm as f32 + 0.5_f32 * (zeta + 1.0_f32);
        flnei[i] = 0.25_f32 * i3 as f32 * y;
    }

    let flne = fint(&flnei, xi);
    let uy = fint(&uyi, xi);
    let epa = exp10(f64::from(flne + flmu - flrho)) as f32;
    Ok(AltFindne {
        flne,
        uy,
        epa,
        flr,
        jhmax,
    })
}

/// Port of `rd` (`kap/private/op_osc.f:254-317`).
///
/// Populates `ff` (`[n_tot * nel * 36]`, indexed `k + n_tot*(n + nel*(i + 6*j))`)
/// and `rr` (`[36][nel][28]`).
///
/// # Errors
/// Returns [`OpMonoError::Unset`] on invalid `fion` (`-1..=28`), `rr` (`1..=28`),
/// or `yy2` bounds (`#169, #921`).
#[allow(clippy::too_many_arguments)]
pub fn rd(
    d: &Op4Stars,
    nel: usize,
    nkz: &[usize; IPE],
    izz: &[i32; IPE],
    ilab: &[i32; 6],
    jh: &[i32; 6],
    ntot: usize,
    fac: &[f64],
) -> Result<(Vec<f32>, Vec<[[f32; 28]; IPE]>), OpMonoError> {
    if fac.len() < nel {
        return Err(unset(&format!(
            "op_osc::rd: fac len {} < nel {nel} (#169)",
            fac.len()
        )));
    }
    let mut ff_buf = vec![0.0_f32; ntot * nel * 36];
    let mut rr_buf = vec![[[0.0_f32; 28]; IPE]; 36];
    for i in 0..6 {
        let itt = itt_of(d, ilab[i], "op_osc::rd")?;
        for j in 0..6 {
            let jnn = jnn_of(d, jh[j] * I3, itt, "op_osc::rd")?;
            let slot = i + 6 * j;
            for n in 0..nel {
                let at = idx3(nkz[n], itt, jnn);
                let izp = izz[n];
                let ne1 = d.ne1p[at];
                let ne2 = d.ne2p[at];
                let mut fion = [None::<f32>; 30];
                for ne in ne1..=ne2 {
                    let s = usize::try_from(ne + 1)
                        .ok()
                        .filter(|&s| s < 30)
                        .ok_or_else(|| {
                            unset(&format!(
                                "op_osc::rd: fion({ne}) outside -1:28"
                            ))
                        })?;
                    fion[s] = Some(d.fionp[idx4(ne, nkz[n], itt, jnn)]);
                }
                for ne in ne1..=ne2.min(izp - 2) {
                    let m = izp - 1 - ne;
                    let mi = usize::try_from(m - 1)
                        .ok()
                        .filter(|&s| s < 28)
                        .ok_or_else(|| {
                            unset(&format!(
                                "op_osc::rd: rr({m}, ...) outside 1:28"
                            ))
                        })?;
                    rr_buf[slot][n][mi] =
                        fion[usize::try_from(ne + 1).unwrap_or(0)].ok_or_else(
                            || unset(&format!("op_osc::rd: fion({ne}) unset")),
                        )?;
                }
                let kp2 = usize::try_from(d.kp2[at]).map_err(|_| {
                    unset(&format!("op_osc::rd: kp2 = {}", d.kp2[at]))
                })?;
                if kp2 + ntot > d.yy2.len() {
                    return Err(unset(&format!(
                        "op_osc::rd: yy2({}) outside array",
                        kp2 + ntot
                    )));
                }
                let base = ntot * (n + nel * slot);
                for k in 0..ntot {
                    ff_buf[base + k] = ff(d, kp2, k, fac[n]);
                }
            }
        }
    }
    Ok((ff_buf, rr_buf))
}

/// Port of `mix` (`kap/private/op_osc.f:344-373`).
#[must_use]
pub fn mix(
    ntot: usize,
    nel: usize,
    fa: &[f32; IPE],
    ff_buf: &[f32],
    rr_buf: &[[[f32; 28]; IPE]],
) -> (Vec<f32>, Vec<[f32; 28]>) {
    let mut rs = vec![0.0_f32; ntot * 36];
    let mut rion = vec![[0.0_f32; 28]; 36];
    for i in 0..6 {
        for j in 0..6 {
            let slot = i + 6 * j;
            let rs_col = &mut rs[slot * ntot..(slot + 1) * ntot];
            for k in 0..ntot {
                let mut acc = 0.0_f32;
                for n in 0..nel {
                    let base = ntot * (n + nel * slot);
                    acc += ff_buf[base + k] * fa[n];
                }
                rs_col[k] = acc;
            }
            for m in 0..28 {
                let mut acc = 0.0_f32;
                for n in 0..nel {
                    acc += rr_buf[slot][n][m] * fa[n];
                }
                rion[slot][m] = acc;
            }
        }
    }
    (rs, rion)
}

/// Port of `scatt` (`kap/private/op_osc.f:768-814`) on the 6x6 subgrid.
#[allow(clippy::too_many_arguments)]
pub fn scatt(
    ih: &[i32; 6],
    jh: &[i32; 6],
    rion: &[[f32; 28]],
    uf: &[f32],
    rs: &mut [f32],
    umesh: &[f32],
    semesh: &[f32],
    dscat: f32,
    ntot: usize,
    epa: f32,
) -> Result<(), OpMonoError> {
    let umin = umesh[0];
    let cscat = epa * 2.375_67e-8_f32;
    for i in 0..6 {
        for j in 0..6 {
            let (ft, fne) = ft_fne(ih[i], jh[j]);
            let slot = i + 6 * j;
            let p = &mut rs[slot * ntot..(slot + 1) * ntot];
            let mut fscat = brckr(ft, fne, &rion[slot], uf)?;
            for f in &mut fscat {
                *f = cscat * (*f - 1.0_f32);
            }
            for n in 1..ntot.saturating_sub(1) {
                let u = umesh[n];
                let se = semesh[n];
                let m = ((u - umin) / dscat) as i32;
                let mi = usize::try_from(m)
                    .ok()
                    .filter(|&s| s < 100)
                    .ok_or_else(|| {
                        unset(&format!(
                            "op_osc::scatt: fscat({m}:{}) outside 0:100",
                            m + 1
                        ))
                    })?;
                let ua = umin + dscat * m as f32;
                let ub = ua + dscat;
                p[n] += ((ub - u) * fscat[mi] + (u - ua) * fscat[mi + 1])
                    / (dscat * se);
            }
            let se = semesh[ntot - 1];
            p[ntot - 1] += fscat[100] / se;
            p[0] += fscat[1] / (1.0_f32 - 0.5_f32 * umin);
        }
    }
    Ok(())
}

/// Port of `screen1` (`kap/private/op_osc.f:816-844`) on the 6x6 subgrid.
#[allow(clippy::too_many_arguments)]
pub fn screen1(
    d: &Op4Stars,
    ih: &[i32; 6],
    jh: &[i32; 6],
    rion: &[[f32; 28]],
    umesh: &[f32],
    ntot: usize,
    epa: f32,
    rs: &mut [f32],
) -> Result<(), OpMonoError> {
    for i in 0..6 {
        for j in 0..6 {
            let (ft, fne) = ft_fne(ih[i], jh[j]);
            let slot = i + 6 * j;
            screen2(
                d,
                ft,
                fne,
                &rion[slot],
                epa,
                ntot,
                umesh,
                &mut rs[slot * ntot..(slot + 1) * ntot],
            )?;
        }
    }
    Ok(())
}

/// Port of `ross` (`kap/private/op_osc.f:319-342`) on the 6x6 subgrid.
#[must_use]
pub fn ross(flmu: f32, dv: f32, ntot: usize, rs: &[f32]) -> [[f32; 6]; 6] {
    let mut rossl = [[0.0_f32; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let slot = i + 6 * j;
            let mut drs = 0.0_f64;
            for &r in &rs[slot * ntot..(slot + 1) * ntot] {
                let dd = 1.0_f64 / f64::from(r);
                drs += dd;
            }
            let oross = 1.0_f64 / (drs * f64::from(dv));
            rossl[i][j] =
                (log10(oross) - 16.552_80_f64 - f64::from(flmu)) as f32;
        }
    }
    rossl
}

/// Port of `deriv3` (`kap/private/op_osc.f:696-714`).
///
/// # Errors
/// Returns [`OpMonoError::Unset`] when `b` falls outside `0.2..=5.0` (or `x2 == 0`
/// / `NaN`) and `|x1| == |x2|`, leaving `fx` uninitialized upstream (`#169, #1315`).
pub fn deriv3(f: [f32; 3], x: [f32; 3]) -> Result<f32, OpMonoError> {
    let x1 = (f[2] - f[1]) / (x[2] - x[1]);
    let x2 = (f[1] - f[0]) / (x[1] - x[0]);
    let b = (x1 / x2).abs();
    let a = (2.0_f32 * x[1] - x[0] - x[2]) / ((x[1] - x[0]) * (x[1] - x[2]));
    let a1 = (x[1] - x[2]) / ((x[0] - x[2]) * (x[0] - x[1]));
    let a2 = (x[1] - x[0]) / ((x[2] - x[1]) * (x[2] - x[0]));
    if (0.2_f32..=5.0_f32).contains(&b) {
        Ok(a * f[1] + a1 * f[0] + a2 * f[2])
    } else if x1.abs() < x2.abs() {
        Ok(1.0_f32.copysign(x1) * x1.abs())
    } else if x2.abs() < x1.abs() {
        Ok(1.0_f32.copysign(x2) * x2.abs())
    } else {
        Err(unset(&format!(
            "op_osc::deriv3 (kap/private/op_osc.f:707-712): fx unset for x1={x1}, x2={x2} (#1315)"
        )))
    }
}

/// Port of `P1` (`kap/private/op_osc.f:743-747`).
#[must_use]
pub fn p1(x: f32, xi: f32, xj: f32) -> f32 {
    (x - xj) * (x - xj) * (2.0_f32 * x - 3.0_f32 * xi + xj)
        / ((xj - xi) * (xj - xi) * (xj - xi))
}

/// Port of `P2` (`kap/private/op_osc.f:749-754`).
#[must_use]
pub fn p2(x: f32, xi: f32, xj: f32) -> f32 {
    -(x - xi) * (x - xi) * (2.0_f32 * x - 3.0_f32 * xj + xi)
        / ((xj - xi) * (xj - xi) * (xj - xi))
}

/// Port of `Px1` (`kap/private/op_osc.f:756-760`).
#[must_use]
pub fn px1(x: f32, xi: f32, xj: f32) -> f32 {
    (x - xi) * (x - xj) * (x - xj) / ((xj - xi) * (xj - xi))
}

/// Port of `Px2` (`kap/private/op_osc.f:762-766`).
#[must_use]
pub fn px2(x: f32, xi: f32, xj: f32) -> f32 {
    (x - xi) * (x - xi) * (x - xj) / ((xj - xi) * (xj - xi))
}

/// Port of `interp3` (`kap/private/op_osc.f:716-741`).
///
/// Arguments slice the central `(2:3, 2:3)` corners as `[i - 2][j - 2]`.
#[must_use]
pub fn interp3(
    f: [[f32; 2]; 2],
    fx: [[f32; 2]; 2],
    fy: [[f32; 2]; 2],
    xi: f32,
    eta: f32,
) -> f32 {
    let x = (xi + 5.0_f32) / 2.0_f32;
    let y = (eta + 5.0_f32) / 2.0_f32;

    let p11 = p1(x, 2.0, 3.0) * p1(y, 2.0, 3.0);
    let p21 = p2(x, 2.0, 3.0) * p1(y, 2.0, 3.0);
    let p12 = p1(x, 2.0, 3.0) * p2(y, 2.0, 3.0);
    let p22 = p2(x, 2.0, 3.0) * p2(y, 2.0, 3.0);
    let px11 = px1(x, 2.0, 3.0) * p1(y, 2.0, 3.0);
    let px21 = px2(x, 2.0, 3.0) * p1(y, 2.0, 3.0);
    let px12 = px1(x, 2.0, 3.0) * p2(y, 2.0, 3.0);
    let px22 = px2(x, 2.0, 3.0) * p2(y, 2.0, 3.0);
    let py11 = p1(x, 2.0, 3.0) * px1(y, 2.0, 3.0);
    let py21 = p2(x, 2.0, 3.0) * px1(y, 2.0, 3.0);
    let py12 = p1(x, 2.0, 3.0) * px2(y, 2.0, 3.0);
    let py22 = p2(x, 2.0, 3.0) * px2(y, 2.0, 3.0);

    f[0][0] * p11
        + f[1][0] * p21
        + f[0][1] * p12
        + f[1][1] * p22
        + fx[0][0] * px11
        + fx[1][0] * px21
        + fx[0][1] * px12
        + fx[1][1] * px22
        + fy[0][0] * py11
        + fy[1][0] * py21
        + fy[0][1] * py12
        + fy[1][1] * py22
}

fn center2x2(m: &[[f32; 6]; 6]) -> [[f32; 2]; 2] {
    [[m[2][2], m[2][3]], [m[3][2], m[3][3]]]
}

/// Port of `interp` (`kap/private/op_osc.f:375-473`) returning `(g, gx, gy)`.
///
/// # Errors
/// Propagates [`OpMonoError::Unset`] from [`deriv3`] (`#169, #1315`).
pub fn interp(
    rossl: &[[f32; 6]; 6],
    xi: f32,
    eta: f32,
    i3: i32,
    ux: f32,
    uy: f32,
) -> Result<(f32, f32, f32), OpMonoError> {
    let mut fx = [[0.0_f32; 6]; 6];
    let mut fy = [[0.0_f32; 6]; 6];
    let mut fxx = [[0.0_f32; 6]; 6];
    let mut fxy = [[0.0_f32; 6]; 6];
    let mut fyx = [[0.0_f32; 6]; 6];
    let mut fyy = [[0.0_f32; 6]; 6];

    for i in 0..=3_usize {
        let x3 = [i as f32, (i + 1) as f32, (i + 2) as f32];
        for j in 1..=4_usize {
            let f3 = [rossl[i][j], rossl[i + 1][j], rossl[i + 2][j]];
            fx[i + 1][j] = deriv3(f3, x3)?;
        }
    }
    for i in 0..=3_usize {
        let x3 = [i as f32, (i + 1) as f32, (i + 2) as f32];
        for j in 1..=4_usize {
            let f3 = [rossl[j][i], rossl[j][i + 1], rossl[j][i + 2]];
            fy[j][i + 1] = deriv3(f3, x3)?;
        }
    }
    for i in 1..=2_usize {
        let x3 = [i as f32, (i + 1) as f32, (i + 2) as f32];
        for j in 2..=3_usize {
            fxx[i + 1][j] = deriv3([fx[i][j], fx[i + 1][j], fx[i + 2][j]], x3)?;
        }
    }
    for i in 1..=2_usize {
        let x3 = [i as f32, (i + 1) as f32, (i + 2) as f32];
        for j in 2..=3_usize {
            fxy[j][i + 1] = deriv3([fx[j][i], fx[j][i + 1], fx[j][i + 2]], x3)?;
        }
    }
    for i in 1..=2_usize {
        let x3 = [i as f32, (i + 1) as f32, (i + 2) as f32];
        for j in 2..=3_usize {
            fyx[i + 1][j] = deriv3([fy[i][j], fy[i + 1][j], fy[i + 2][j]], x3)?;
        }
    }
    for i in 1..=2_usize {
        let x3 = [i as f32, (i + 1) as f32, (i + 2) as f32];
        for j in 2..=3_usize {
            fyy[j][i + 1] = deriv3([fy[j][i], fy[j][i + 1], fy[j][i + 2]], x3)?;
        }
    }

    let g = interp3(center2x2(rossl), center2x2(&fx), center2x2(&fy), xi, eta);
    let gx_raw =
        interp3(center2x2(&fx), center2x2(&fxx), center2x2(&fxy), xi, eta);
    let gy_raw =
        interp3(center2x2(&fy), center2x2(&fyx), center2x2(&fyy), xi, eta);
    let gy = 0.5_f32 * gy_raw / uy;
    let gx = (80.0_f32 / i3 as f32) * (0.5_f32 * gx_raw - gy * ux);
    Ok((g, gx, gy))
}

/// Port of `GET` (`kap/private/op_osc.f:561-610`).
///
/// # Errors
/// Returns [`OpMonoError::Stop`] when `n <= 0` or [`OpMonoError::Unset`] when
/// `n > 6` (`#169, #1315`).
pub fn get(f: &mut [f32; 6], n: usize) -> Result<(), OpMonoError> {
    if n == 0 {
        println!(" Error in subroutine GET: N=          0");
        return Err(OpMonoError::Stop(String::from("op_osc::get: N <= 0")));
    }
    if n > 6 {
        return Err(unset(&format!(
            "op_osc::get (kap/private/op_osc.f:569): N = {n} > 6 (#1315)"
        )));
    }
    if n == 1 {
        f[0] = 0.0;
        return Ok(());
    }
    if n == 2 {
        f[0] = f[1] - f[0];
        f[1] = f[0];
        return Ok(());
    }
    let (fp1, fpn) = if n == 3 {
        (
            0.5_f32 * (-3.0_f32 * f[0] + 4.0_f32 * f[1] - f[2]),
            0.5_f32 * (f[0] - 4.0_f32 * f[1] + 3.0_f32 * f[2]),
        )
    } else {
        (
            (-11.0_f32 * f[0] + 18.0_f32 * f[1] - 9.0_f32 * f[2]
                + 2.0_f32 * f[3])
                / 6.0_f32,
            (11.0_f32 * f[n - 1] - 18.0_f32 * f[n - 2] + 9.0_f32 * f[n - 3]
                - 2.0_f32 * f[n - 4])
                / 6.0_f32,
        )
    };

    let mut d = [0.0_f32; 6];
    let mut t = [0.0_f32; 6];
    d[0] = -0.5_f32;
    t[0] = 0.5_f32 * (-f[0] + f[1] - fp1);
    for j in 1..(n - 1) {
        d[j] = -1.0_f32 / (4.0_f32 + d[j - 1]);
        t[j] = -d[j] * (f[j - 1] - 2.0_f32 * f[j] + f[j + 1] - t[j - 1]);
    }
    d[n - 1] = (fpn + f[n - 2] - f[n - 1] - t[n - 2]) / (2.0_f32 + d[n - 2]);
    for j in (0..(n - 1)).rev() {
        d[j] = d[j] * d[j + 1] + t[j];
    }
    for j in 1..(n - 1) {
        f[j] = -f[j] + f[j + 1] - 2.0_f32 * d[j] - d[j + 1];
    }
    f[0] = fp1;
    f[n - 1] = fpn;
    Ok(())
}

/// Port of `DERIV` (`kap/private/op_osc.f:507-558`).
#[must_use]
pub fn deriv(
    f: &[[f32; 6]; 6],
) -> ([[f32; 6]; 6], [[f32; 6]; 6], [[f32; 6]; 6]) {
    let mut fx = [[0.0_f32; 6]; 6];
    let mut fy = [[0.0_f32; 6]; 6];
    let mut fxy = [[0.0_f32; 6]; 6];
    let mut c = [0.0_f32; 6];

    for j in 0..6 {
        for i in 0..6 {
            c[i] = f[i][j];
        }
        let _ = get(&mut c, 6);
        for i in 0..6 {
            fx[i][j] = c[i];
        }
    }
    for i in 0..6 {
        c.copy_from_slice(&f[i]);
        let _ = get(&mut c, 6);
        fy[i].copy_from_slice(&c);
    }
    for i in 0..6 {
        c.copy_from_slice(&fx[i]);
        let _ = get(&mut c, 6);
        fxy[i].copy_from_slice(&c);
    }
    (fx, fy, fxy)
}

/// Port of `INTERP2` (`kap/private/op_osc.f:613-692`).
///
/// # Errors
/// Returns [`OpMonoError::Unset`] if grid indices `(I, J)` fall outside
/// `0..=4` (`#169, #1315`).
#[allow(clippy::too_many_arguments)]
pub fn interp2(
    f: &[[f32; 6]; 6],
    fx: &[[f32; 6]; 6],
    fy: &[[f32; 6]; 6],
    fxy: &[[f32; 6]; 6],
    xi: f32,
    eta: f32,
) -> Result<(f32, f32, f32), OpMonoError> {
    let mut y = (eta + 5.0_f32) / 2.0_f32;
    let mut x = (xi + 5.0_f32) / 2.0_f32;
    let i_i32 = (x + 1.0e-5_f32) as i32;
    if (x - i_i32 as f32).abs() <= 1.0e-5_f32 {
        x = i_i32 as f32;
    }
    let j_i32 = (y + 1.0e-5_f32) as i32;
    if (y - j_i32 as f32).abs() <= 1.0e-5_f32 {
        y = j_i32 as f32;
    }
    let i = usize::try_from(i_i32).ok().filter(|&v| v <= 4).ok_or_else(|| {
        unset(&format!(
            "op_osc::interp2 (kap/private/op_osc.f:646): I = {i_i32} outside 0..=4 (#1315)"
        ))
    })?;
    let j = usize::try_from(j_i32).ok().filter(|&v| v <= 4).ok_or_else(|| {
        unset(&format!(
            "op_osc::interp2 (kap/private/op_osc.f:646): J = {j_i32} outside 0..=4 (#1315)"
        ))
    })?;

    let mut b = [0.0_f32; 16];
    b[0] = f[i][j];
    b[1] = fy[i][j];
    b[2] =
        3.0_f32 * (-f[i][j] + f[i][j + 1]) - 2.0_f32 * fy[i][j] - fy[i][j + 1];
    b[3] = 2.0_f32 * (f[i][j] - f[i][j + 1]) + fy[i][j] + fy[i][j + 1];

    b[4] = fx[i][j];
    b[5] = fxy[i][j];
    b[6] = 3.0_f32 * (-fx[i][j] + fx[i][j + 1])
        - 2.0_f32 * fxy[i][j]
        - fxy[i][j + 1];
    b[7] = 2.0_f32 * (fx[i][j] - fx[i][j + 1]) + fxy[i][j] + fxy[i][j + 1];

    b[8] =
        3.0_f32 * (-f[i][j] + f[i + 1][j]) - 2.0_f32 * fx[i][j] - fx[i + 1][j];
    b[9] = 3.0_f32 * (-fy[i][j] + fy[i + 1][j])
        - 2.0_f32 * fxy[i][j]
        - fxy[i + 1][j];
    b[10] = 9.0_f32 * (f[i][j] - f[i + 1][j] + f[i + 1][j + 1] - f[i][j + 1])
        + 6.0_f32 * (fx[i][j] - fx[i][j + 1] + fy[i][j] - fy[i + 1][j])
        + 4.0_f32 * fxy[i][j]
        + 3.0_f32
            * (fx[i + 1][j] - fx[i + 1][j + 1] - fy[i + 1][j + 1]
                + fy[i][j + 1])
        + 2.0_f32 * (fxy[i][j + 1] + fxy[i + 1][j])
        + fxy[i + 1][j + 1];
    b[11] = 6.0_f32 * (-f[i][j] + f[i + 1][j] - f[i + 1][j + 1] + f[i][j + 1])
        + 4.0_f32 * (-fx[i][j] + fx[i][j + 1])
        + 3.0_f32
            * (-fy[i][j] + fy[i + 1][j] + fy[i + 1][j + 1] - fy[i][j + 1])
        + 2.0_f32
            * (-fx[i + 1][j] + fx[i + 1][j + 1] - fxy[i][j] - fxy[i][j + 1])
        - fxy[i + 1][j]
        - fxy[i + 1][j + 1];

    b[12] = 2.0_f32 * (f[i][j] - f[i + 1][j]) + fx[i][j] + fx[i + 1][j];
    b[13] = 2.0_f32 * (fy[i][j] - fy[i + 1][j]) + fxy[i][j] + fxy[i + 1][j];
    b[14] = 6.0_f32 * (-f[i][j] + f[i + 1][j] - f[i + 1][j + 1] + f[i][j + 1])
        + 4.0_f32 * (-fy[i][j] + fy[i + 1][j])
        + 3.0_f32
            * (-fx[i][j] - fx[i + 1][j] + fx[i + 1][j + 1] + fx[i][j + 1])
        + 2.0_f32
            * (fy[i + 1][j + 1] - fy[i][j + 1] - fxy[i][j] - fxy[i + 1][j])
        - fxy[i + 1][j + 1]
        - fxy[i][j + 1];
    b[15] = 4.0_f32 * (f[i][j] - f[i + 1][j] + f[i + 1][j + 1] - f[i][j + 1])
        + 2.0_f32
            * (fx[i][j] + fx[i + 1][j] - fx[i + 1][j + 1] - fx[i][j + 1]
                + fy[i][j]
                - fy[i + 1][j]
                - fy[i + 1][j + 1]
                + fy[i][j + 1])
        + fxy[i][j]
        + fxy[i + 1][j]
        + fxy[i + 1][j + 1]
        + fxy[i][j + 1];

    let u = x - i as f32;
    let v = y - j as f32;
    let g = b[0]
        + v * (b[1] + v * (b[2] + v * b[3]))
        + u * (b[4]
            + v * (b[5] + v * (b[6] + v * b[7]))
            + u * (b[8]
                + v * (b[9] + v * (b[10] + v * b[11]))
                + u * (b[12] + v * (b[13] + v * (b[14] + v * b[15])))));
    let gx = b[4]
        + v * (b[5] + v * (b[6] + v * b[7]))
        + u * (2.0_f32 * (b[8] + v * (b[9] + v * (b[10] + v * b[11])))
            + u * (3.0_f32 * (b[12] + v * (b[13] + v * (b[14] + v * b[15])))));
    let gy = b[1]
        + u * (b[5] + u * (b[9] + u * b[13]))
        + v * (2.0_f32 * (b[2] + u * (b[6] + u * (b[10] + u * b[14])))
            + v * (3.0_f32 * (b[3] + u * (b[7] + u * (b[11] + u * b[15])))));

    Ok((g, gx, gy))
}

/// Port of `eval_alt_op` (`kap/private/op_eval.f90:408-532`).
///
/// # Errors
/// Returns [`OpMonoError::Ierr`] for out-of-range `nel`/`izzp`/`fap`/`logT`/
/// `logRho`/solver/scattering, [`OpMonoError::Stop`] on missing `flrh` bracket,
/// or [`OpMonoError::Unset`] on unset/OOB upstream paths (`#169`).
pub fn eval_alt_op(
    d: &Op4Stars,
    args: &OpMonoArgs,
    fltp: f64,
    flrhop: f64,
    screening: bool,
) -> Result<OpMonoGetKap, OpMonoError> {
    let nel = args.nel;
    if nel == 0 || nel > IPE {
        let n = i32::try_from(nel).unwrap_or(i32::MAX);
        emit(&format!(" OP - NUMBER OF ELEMENTS OUT OF RANGE:{}", int(n)));
        return Err(OpMonoError::Ierr(
            1,
            format!("eval_alt_op: nel = {nel} out of range"),
        ));
    }
    if args.izzp.len() < nel || args.fap.len() < nel || args.fac.len() < nel {
        return Err(unset(&format!(
            "eval_alt_op: args slices shorter than nel = {nel} (#169)"
        )));
    }
    let mut izz = [0_i32; IPE];
    let mut fa = [0.0_f32; IPE];
    for i in 0..nel {
        if !KZ.contains(&args.izzp[i]) {
            emit(&format!(
                " OP - CHEM. ELEMENT CANNOT BE INCLUDED: Z = {}",
                int(args.izzp[i])
            ));
            return Err(OpMonoError::Ierr(
                8,
                format!("eval_alt_op: Z = {} not in OP", args.izzp[i]),
            ));
        }
        izz[i] = args.izzp[i];
        let f = args.fap[i] as f32;
        fa[i] = f;
        if f < 0.0 {
            emit(&format!(" OP - NEGATIVE FRACTIONAL ABUNDANCE:{}", real4(f)));
            return Err(OpMonoError::Ierr(
                7,
                format!("eval_alt_op: fa({}) = {f} < 0", i + 1),
            ));
        }
    }

    let (flmu, nkz) = abund(nel, &izz, &fa)?;
    let m = d.msh()?;
    let ntot = usize::try_from(m.ntot).unwrap_or(0);
    let flt = fltp as f32;
    let flrho = flrhop as f32;

    let Some((ilab, xi, ih)) = xindex(flt, I3) else {
        return Err(OpMonoError::Ierr(
            102,
            format!("op_osc::xindex: logT = {flt} outside 3.5-8"),
        ));
    };
    let (jhmin, jhmax) = jrange(&ih, I3)?;
    let fne =
        findne(d, &ilab, &fa, nel, &nkz, jhmin, jhmax, flrho, xi, flmu, I3)?;
    let (jh, eta) = yindex(jhmin, fne.jhmax, fne.flne, I3);
    let ux = findux(&fne.flr, xi, eta);

    let (ff_buf, rr_buf) =
        rd(d, nel, &nkz, &izz, &ilab, &jh, ntot, &args.fac[..nel])?;
    let (mut rs, rion) = mix(ntot, nel, &fa, &ff_buf, &rr_buf);
    if screening {
        scatt(
            &ih, &jh, &rion, &m.uf, &mut rs, &m.umesh, &m.semesh, m.dscat,
            ntot, fne.epa,
        )?;
        screen1(d, &ih, &jh, &rion, &m.umesh, ntot, fne.epa, &mut rs)?;
    }

    let rossl = ross(flmu, m.dv, ntot, &rs);
    let (g, gx, gy) = interp(&rossl, xi, eta, I3, ux, fne.uy)?;
    Ok(OpMonoGetKap {
        g1: f64::from(g),
        gx1: f64::from(gx),
        gy1: f64::from(gy),
    })
}

/// Port of `op_mono_alt_get_kap` (`kap/public/kap_lib.f90:580-608`).
///
/// # Errors
/// Returns [`OpMonoError::Ierr`] with `-1` if `kap_is_initialized` is `false`,
/// or delegates to [`eval_alt_op`].
pub fn op_mono_alt_get_kap(
    d: &Op4Stars,
    kap_is_initialized: bool,
    args: &OpMonoArgs,
    fltp: f64,
    flrhop: f64,
    screening: bool,
) -> Result<OpMonoGetKap, OpMonoError> {
    if !kap_is_initialized {
        return Err(OpMonoError::Ierr(
            -1,
            String::from("op_mono_alt_get_kap: kap is not initialized"),
        ));
    }
    eval_alt_op(d, args, fltp, flrhop, screening)
}
