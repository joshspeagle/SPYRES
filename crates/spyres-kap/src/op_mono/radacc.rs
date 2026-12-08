// SPDX-License-Identifier: GPL-3.0-or-later
//! OP monochromatic radiative accelerations of `op_mono_method = 'hu'`
//! (Hu et al. 2011, MNRAS 418), `#286` package P4.
//!
//! Ports, from MESA `26.4.1`:
//!
//! - `kap/public/kap_lib.f90`: `op_mono_get_radacc` (`:482-514`);
//! - `kap/private/op_eval.f90`: `eval_op_radacc` (`:67-242`);
//! - `kap/private/op_radacc.f90`: `abund` (`:39-91`), `rd` (`:94-208`),
//!   `mix` (`:210-231`), `ross` (`:233-272`) and `interp` (`:274-308`).
//!
//! The temperature and density indexing, `findne`, the scattering and
//! screening corrections and the cubic fits are shared with the opacity
//! (`op_common.f`, `op_load.f`; [`super::hu`]).
//!
//! # Arithmetic reproduced
//! - Single precision (`real`) in upstream's order, with a rounding to `f32`
//!   on each assignment to a `real`. Unlike `op_ev.f90`:
//!   - `abund`'s `c1 = 1./(1.-a1)` is single precision (`:84`);
//!   - `mix` is `dot_product` of two `real` arrays: a sequential `f32` sum
//!     from `0.` (`:223, 227`);
//!   - `ross`'s `oross = 1./(drs*dv)` is a `real` (`:243, 260`), and the
//!     Bohr-radius term is the default-`REAL` literal `16.55280` (`:261`).
//! - The transcendentals are `crmath`'s `log10` (`op_radacc.o` and
//!   `op_eval.o` import `__crmath_MOD_log10_r_dp_`) on doubles:
//!   [`spyres_math::log10`].
//! - `eval_op_radacc`'s `const` is a `real` (`op_eval.f90:88, 233`); `grl1`
//!   is a double accumulated from it (`:235`).
//!
//! # Where SPYRES errors and upstream does not
//! Reads past what upstream set (`umesh`/`semesh` past `ntot`, the
//! radiative-acceleration tables outside their arrays) and an element of the
//! radiative-acceleration list missing from the mixture (`abund`'s `k1 = -1`,
//! `:65-73`) are [`OpMonoError::Unset`] (`#169`; deferred `#930`
//! for `abund` `k1 = -1`, `#931` for `rd` `umesh`/`semesh`, `#1386` for
//! remaining array bounds). The OP4STARS 1.3 data reached by the
//! reference evaluations reach none of them.

// The loops index several upstream arrays with the same Fortran index, in
// upstream's order; iterator forms would obscure the correspondence.
#![allow(clippy::needless_range_loop)]

use spyres_math::log10;

use super::fortran_write::int;
use super::hu::{
    emit, findne, findux, fint, itt_of, jnn_of, jrange, scatt, screen1, unset,
    xindex, yindex, OpMonoArgs, AMASS, I3,
};
use super::op4stars::{idx3, idx4, Op4Stars, IPE, KZ, NRAD};
use super::OpMonoError;

/// What `op_mono_get_radacc` returns (`kap/public/kap_lib.f90:482-514`).
#[derive(Debug, Clone, PartialEq)]
pub struct OpMonoRadacc {
    /// `g1`: $\log_{10}\kappa_{\mathrm{R}}$ of the mixture.
    pub g1: f64,
    /// `grl1(1:kk)`: $\log_{10} g_{\mathrm{rad}}$ of each selected element
    /// (cm s$^{-2}$).
    pub grl1: Vec<f64>,
}

/// `op_mono_get_radacc` (`kap/public/kap_lib.f90:482-514`) →
/// `eval_op_radacc` (`kap/private/op_eval.f90:67-242`).
///
/// `izk(1:kk)` are the atomic numbers of the elements whose radiative
/// acceleration is wanted; `args` is the mixture (`nel`, `izzp`, `fap`,
/// `fac`); `flux` is the local radiative flux $L/4\pi r^2$ (cgs); `fltp` and
/// `flrhop` are $\log_{10} T$ and $\log_{10}\rho$.
///
/// The `kap_is_initialized` test (`kap_lib.f90:506-509`) always passes in a
/// star run and is not mirrored.
///
/// # Errors
/// [`OpMonoError::Ierr`] with upstream's code where `eval_op_radacc` returns
/// one: `1` (element count), `5` (selected element not in OP), `7`
/// (negative fraction), `8` (mixture element not in OP), `102` (`xindex`),
/// `101` and `10` (`findne`), `11`/`12` (`FDETA`, through `scatt`). Upstream
/// prints a line for most; so does this, on standard output.
/// [`OpMonoError::Stop`] and [`OpMonoError::Unset`] as for the opacity.
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
pub fn op_mono_get_radacc(
    d: &Op4Stars,
    izk: &[i32],
    args: &OpMonoArgs,
    flux: f64,
    fltp: f64,
    flrhop: f64,
    screening: bool,
) -> Result<OpMonoRadacc, OpMonoError> {
    let kk = izk.len();
    let nel = args.nel;
    // `op_eval.f90:95-99`.
    if nel == 0 || nel > IPE {
        let n = i32::try_from(nel).unwrap_or(i32::MAX);
        emit(&format!(" OP - NUMBER OF ELEMENTS OUT OF RANGE:{}", int(n)));
        return Err(OpMonoError::Ierr(
            1,
            format!("eval_op_radacc: nel = {nel} out of range"),
        ));
    }
    if kk > NRAD {
        return Err(unset(&format!(
            "eval_op_radacc: kk = {kk} elements exceed iz1(nrad = {NRAD})"
        )));
    }
    // `:107-120`.
    for &z in izk {
        if !KZ.contains(&z) {
            emit(&format!(
                " OP - SELECTED ELEMENT CANNOT BE TREATED: Z = {}",
                int(z)
            ));
            emit(
                " OP supports C, N, O, Ne, Na, Mg, Al, Si, S, Ar, Ca, Cr, \
                 Mn, Fe, and Ni",
            );
            return Err(OpMonoError::Ierr(
                5,
                format!("eval_op_radacc: selected Z = {z} not in OP"),
            ));
        }
    }
    // `:122-138`.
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
                format!("eval_op_radacc: Z = {} not in OP", args.izzp[i]),
            ));
        }
        izz[i] = args.izzp[i];
        #[allow(clippy::cast_possible_truncation)]
        let f = args.fap[i] as f32;
        fa[i] = f;
        if f < 0.0 {
            emit(&format!(
                " OP - NEGATIVE FRACTIONAL ABUNDANCE:{}",
                super::fortran_write::real4(f)
            ));
            return Err(OpMonoError::Ierr(
                7,
                format!("eval_op_radacc: fa({}) = {f} < 0", i + 1),
            ));
        }
    }

    // `:143`.
    let ab = abund(nel, &izz, izk, &fa)?;
    // `:152`.
    let m = d.msh()?;
    let ntot = usize::try_from(m.ntot).unwrap_or(0);

    // `:158-159`.
    #[allow(clippy::cast_possible_truncation)]
    let flt = fltp as f32;
    #[allow(clippy::cast_possible_truncation)]
    let flrho = flrhop as f32;

    // `:168-172`.
    let Some((ilab, xi, ih)) = xindex(flt) else {
        emit(" xindex errored in radacc");
        return Err(OpMonoError::Ierr(
            102,
            format!("xindex: logT = {flt} outside 3.5-8"),
        ));
    };
    // `:180`.
    let (jhmin, jhmax) = jrange(&ih)?;
    // `:186-190`.
    let fne = match findne(
        d, &ilab, &fa, nel, &ab.nkz, jhmin, jhmax, flrho, flt, xi, ab.flmu,
    ) {
        Ok(f) => f,
        Err(e) => {
            if matches!(e, OpMonoError::Ierr(..)) {
                emit(" findne encountered error in radacc");
            }
            return Err(e);
        }
    };
    // `:196-200`.
    let (jh, eta) = yindex(jhmin, fne.jhmax, fne.flne);
    let _ux = findux(&fne.flr, xi, eta);

    // `:205-209`: `rd` then `mix`.
    let r = rd(
        d, kk, &ab.kzz, nel, &ab.nkz, &izz, &ilab, &jh, ntot, &m.umesh,
        &m.semesh, &args.fac,
    )?;
    let mut rs = vec![0.0_f32; ntot * 16];
    let rion = mix(ntot, nel, &fa, d, &r, &args.fac, &mut rs);

    if screening {
        // `:212-220`: `scatt`'s `ierr` returns without a message.
        scatt(
            &ih, &jh, &rion, &m.uf, &mut rs, &m.umesh, &m.semesh, m.dscat,
            ntot, fne.epa,
        )?;
        screen1(d, &ih, &jh, &rion, &m.umesh, ntot, fne.epa, &mut rs)?;
    }

    // `:224`.
    let (rossl, gaml) = ross(kk, ab.flmu, m.dv, ntot, &rs, &r.ta);
    // `:229`.
    let (g, f) = interp(kk, &rossl, &gaml, xi, eta);

    // `:233-238`: `const` is a `real`.
    #[allow(clippy::cast_possible_truncation)]
    let cnst = (13.302_95_f64 + log10(flux)) as f32;
    let grl1 = (0..kk)
        .map(|k2| {
            f64::from(cnst + ab.flmu) - log10(f64::from(ab.am1[k2]))
                + f64::from(f[k2])
                + f64::from(g)
        })
        .collect();
    Ok(OpMonoRadacc {
        g1: f64::from(g),
        grl1,
    })
}

/// An unset or out-of-bounds read recorded by a deferred issue
/// (`#169`).
fn unset_deferred(msg: &str, issue: &str) -> OpMonoError {
    OpMonoError::Unset(format!("{msg} (#169, {issue})"))
}

/// What `abund` of `op_radacc` returns (`op_radacc.f90:39-91`).
pub struct AbundRad {
    /// $\log_{10} \mu_{\mathrm{cgs}}$.
    pub flmu: f32,
    /// `kzz(1:kk)`: 1-based mixture index of each selected element.
    pub kzz: Vec<usize>,
    /// `am1(1:kk)`: atomic mass of each selected element.
    pub am1: Vec<f32>,
    /// `fmu1(1:kk)`, computed for Fortran parity (`abund`, `op_radacc.f90:82-87`);
    /// not used by radiative accelerations.
    pub(crate) _fmu1: Vec<f32>,
    /// `nkz(1:nel)`: 1-based OP element index of each mixture element.
    pub nkz: [usize; IPE],
}

/// `abund` (`kap/private/op_radacc.f90:39-91`).
pub fn abund(
    nel: usize,
    izz: &[i32; IPE],
    iz1: &[i32],
    fa: &[f32; IPE],
) -> Result<AbundRad, OpMonoError> {
    let kk = iz1.len();
    let mut amamu = [0.0_f32; IPE];
    let mut nkz = [0_usize; IPE];
    // `:50-63`: eval_op_radacc has already checked every izz against kz.
    for k in 0..nel {
        let Some(m) = KZ.iter().position(|&z| z == izz[k]) else {
            return Err(unset(&format!(
                "abund (op_radacc): kz(m) not found for izz({}) = {}; nkz \
                 stays -1",
                k + 1,
                izz[k]
            )));
        };
        amamu[k] = AMASS[m];
        nkz[k] = m + 1;
    }
    // `:65-74`: `k1` is the last mixture element with the selected `Z`, and
    // keeps its value from the previous `k2` when none matches.
    let mut k1: Option<usize> = None;
    let mut kzz = vec![0_usize; kk];
    let mut am1 = vec![0.0_f32; kk];
    for k2 in 0..kk {
        for k in 0..nel {
            if izz[k] == iz1[k2] {
                k1 = Some(k);
            }
        }
        // `k1` is not reset for each `k2` (`:65`; deferred #930).
        let Some(k1v) = k1 else {
            return Err(unset_deferred(
                &format!(
                    "abund (op_radacc): selected Z = {} is not in the \
                     mixture, so k1 = -1 indexes amamu(-1)",
                    iz1[k2]
                ),
                "#930",
            ));
        };
        kzz[k2] = k1v + 1;
        am1[k2] = amamu[k1v];
    }
    // `:77-80`.
    let mut fmu = 0.0_f32;
    for k in 0..nel {
        fmu += fa[k] * amamu[k];
    }
    // `:82-87`.
    let mut fmu1 = vec![0.0_f32; kk];
    for k2 in 0..kk {
        let n = kzz[k2] - 1;
        let a1 = fa[n];
        let c1 = 1.0_f32 / (1.0_f32 - a1);
        let fmu0 = c1 * (fmu - fa[n] * amamu[n]);
        #[allow(clippy::cast_possible_truncation)]
        let v = (f64::from(a1 * (am1[k2] - fmu0)) * 1.660_531e-24_f64) as f32;
        fmu1[k2] = v;
    }
    // `:89-90`.
    #[allow(clippy::cast_possible_truncation)]
    let fmu = (f64::from(fmu) * 1.660_531e-24_f64) as f32;
    #[allow(clippy::cast_possible_truncation)]
    let flmu = log10(f64::from(fmu)) as f32;
    Ok(AbundRad {
        flmu,
        kzz,
        am1,
        _fmu1: fmu1,
        nkz,
    })
}

/// What `rd` of `op_radacc` leaves for `mix` and `ross`.
pub struct Rd {
    /// `kp2` offset into `yy2` of `ff(:, n, i, j)`, as `[slot][n]`, with
    /// `slot = i + 4 j` (0-based).
    pub off: Vec<Vec<usize>>,
    /// `rr(1:28, n, i, j)` as `[slot][m][n]`.
    pub rr: Vec<[[f32; IPE]; 28]>,
    /// `ta(1:ntot, k2, i, j)` as `[k2][slot][l]`; zero where `rd` does not
    /// write (`ta = 0.`, `:149`).
    pub ta: Vec<Vec<Vec<f32>>>,
}

/// `rd` (`kap/private/op_radacc.f90:94-208`): the cross-section offsets,
/// the ion populations `rr`, and `ta`, the cross section minus the
/// radiative-acceleration table of each selected element.
///
/// `ff` is zeroed over its whole extent (`:145`), filled for `k <= ntot`
/// (`:169-171`) and scaled by `fac(n)` over the whole extent (`:173-177`;
/// deferred `#921`), so past `ntot` it is zero; [`super::hu::ff`] gives the
/// filled points.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
pub fn rd(
    d: &Op4Stars,
    kk: usize,
    kzz: &[usize],
    nel: usize,
    nkz: &[usize; IPE],
    izz: &[i32; IPE],
    ilab: &[i32; 4],
    jh: &[i32; 4],
    ntot: usize,
    umesh: &[f32],
    semesh: &[f32],
    fac: &[f64],
) -> Result<Rd, OpMonoError> {
    let mut off = vec![vec![0_usize; nel]; 16];
    let mut rr = vec![[[0.0_f32; IPE]; 28]; 16];
    let mut ta = vec![vec![vec![0.0_f32; ntot]; 16]; kk];
    // `ff(l, n, i, j)` after `rd`: zero past `ntot`.
    let ffv = |o: usize, l: usize, f: f64| -> f32 {
        if l < ntot {
            super::hu::ff(d, o, l, f)
        } else {
            0.0
        }
    };
    for i in 0..4 {
        let itt = itt_of(d, ilab[i], "rd (op_radacc)")?;
        for j in 0..4 {
            let slot = i + 4 * j;
            let jnn = jnn_of(d, jh[j] * I3, itt, "rd (op_radacc)")?;
            for n in 0..nel {
                let at = idx3(nkz[n], itt, jnn);
                let izp = izz[n];
                let ne1 = d.ne1p[at];
                let ne2 = d.ne2p[at];
                // `:164-167`.
                for ne in ne1..=ne2 {
                    if !(-1..=28).contains(&ne) {
                        return Err(unset(&format!(
                            "rd (op_radacc): fion({ne}) outside -1:28"
                        )));
                    }
                    if ne <= ne2.min(izp - 2) {
                        let mm = izp - 1 - ne;
                        let mi = usize::try_from(mm - 1)
                            .ok()
                            .filter(|&s| s < 28)
                            .ok_or_else(|| {
                                unset(&format!(
                                    "rd (op_radacc): rr({mm}, ...) outside 1:28"
                                ))
                            })?;
                        rr[slot][mi][n] = d.fionp[idx4(ne, nkz[n], itt, jnn)];
                    }
                }
                // `:169-171`.
                let kp2 = usize::try_from(d.kp2[at]).map_err(|_| {
                    unset(&format!("rd (op_radacc): kp2 = {}", d.kp2[at]))
                })?;
                if kp2 + ntot > d.yy2.len() {
                    return Err(unset(&format!(
                        "rd (op_radacc): yy2({}) outside the array",
                        kp2 + ntot
                    )));
                }
                off[slot][n] = kp2;
                // `:179-204`: the first selected element that is `n`.
                let Some(k2) = (0..kk).find(|&k2| kzz[k2] == n + 1) else {
                    continue;
                };
                let a3 = idx3(nkz[kzz[k2] - 1], itt, jnn);
                let kp3 = usize::try_from(d.kp3[a3]).map_err(|_| {
                    unset(&format!("rd (op_radacc): kp3 = {}", d.kp3[a3]))
                })?;
                let npp = usize::try_from(d.npp[a3]).unwrap_or(0);
                if kp3 + npp > d.yx.len() {
                    return Err(unset(&format!(
                        "rd (op_radacc): yx({}) outside the array",
                        kp3 + npp
                    )));
                }
                let point = |l: usize| -> Result<(f32, f32), OpMonoError> {
                    // `umesh(l)`, `semesh(l)` past `ntot` are unset work
                    // array entries upstream.
                    // No check that `ib <= ntot` (`:184-201`; deferred
                    // #931).
                    if l == 0 || l > ntot {
                        return Err(unset_deferred(
                            &format!(
                                "rd (op_radacc): semesh({l}) outside 1:{ntot}"
                            ),
                            "#931",
                        ));
                    }
                    Ok((umesh[l - 1], semesh[l - 1]))
                };
                let tak = &mut ta[k2][slot];
                let fac_n = fac[n];
                let o = off[slot][n];
                let mut ib = 1_usize;
                let mut yb = d.yx[kp3];
                let (_u, se) = point(ib)?;
                tak[0] = se * ffv(o, 0, fac_n) - yb;
                for mm in 2..=npp {
                    let ia = ib;
                    let ya = yb;
                    let nxv = d.nx[mm - 1 + kp3];
                    ib = usize::try_from(nxv).map_err(|_| {
                        unset(&format!("rd (op_radacc): nx = {nxv}"))
                    })?;
                    yb = d.yx[mm - 1 + kp3];
                    #[allow(clippy::cast_possible_wrap)]
                    let dd = (yb - ya) / (ib as i64 - ia as i64) as f32;
                    for l in (ia + 1)..ib {
                        let (_u, se) = point(l)?;
                        tak[l - 1] = se * ffv(o, l - 1, fac_n)
                            - (ya + (l - ia) as f32 * dd);
                    }
                    let (_u, se) = point(ib)?;
                    tak[ib - 1] = se * ffv(o, ib - 1, fac_n) - yb;
                }
            }
        }
    }
    Ok(Rd { off, rr, ta })
}

/// `mix` (`kap/private/op_radacc.f90:210-231`): `rs(n, i, j) =
/// dot_product(ff(n, 1:nel, i, j), fa(1:nel))` and the same for `rion`, as
/// sequential `f32` sums from zero. Returns `rion` as `[slot][m]`.
pub fn mix(
    ntot: usize,
    nel: usize,
    fa: &[f32; IPE],
    d: &Op4Stars,
    r: &Rd,
    fac: &[f64],
    rs: &mut [f32],
) -> Vec<[f32; 28]> {
    let mut rion = vec![[0.0_f32; 28]; 16];
    for slot in 0..16 {
        let col = &mut rs[slot * ntot..(slot + 1) * ntot];
        for (k, out) in col.iter_mut().enumerate() {
            let mut s = 0.0_f32;
            for n in 0..nel {
                s += super::hu::ff(d, r.off[slot][n], k, fac[n]) * fa[n];
            }
            *out = s;
        }
        for mm in 0..28 {
            let mut s = 0.0_f32;
            for n in 0..nel {
                s += r.rr[slot][mm][n] * fa[n];
            }
            rion[slot][mm] = s;
        }
    }
    rion
}

/// `ross` (`kap/private/op_radacc.f90:233-272`): `rossl(i, j)` and
/// `gaml(i, j, k2)`, as `[i][j]` and `[k2][i][j]`.
#[allow(clippy::cast_possible_truncation)]
#[must_use]
pub fn ross(
    kk: usize,
    flmu: f32,
    dv: f32,
    ntot: usize,
    rs: &[f32],
    ta: &[Vec<Vec<f32>>],
) -> ([[f32; 4]; 4], Vec<[[f32; 4]; 4]>) {
    let mut rossl = [[0.0_f32; 4]; 4];
    let mut gaml = vec![[[0.0_f32; 4]; 4]; kk];
    for i in 0..4 {
        for j in 0..4 {
            let slot = i + 4 * j;
            let mut drs = 0.0_f64;
            let mut dgm = vec![0.0_f64; kk];
            for n in 0..ntot {
                let dd = 1.0_f64 / f64::from(rs[slot * ntot + n]);
                drs += dd;
                for k2 in 0..kk {
                    let tt = ta[k2][slot][n];
                    dgm[k2] += f64::from(tt) * dd;
                }
            }
            // `oross` is a `real`; `16.55280` a default-`REAL` literal.
            let oross = (1.0_f64 / (drs * f64::from(dv))) as f32;
            rossl[i][j] = (log10(f64::from(oross))
                - f64::from(16.552_80_f32)
                - f64::from(flmu)) as f32;
            for k2 in 0..kk {
                gaml[k2][i][j] = if dgm[k2] > 0.0 {
                    let v = dgm[k2] * f64::from(dv);
                    log10(v) as f32
                } else {
                    -30.0
                };
            }
        }
    }
    (rossl, gaml)
}

/// `interp` (`kap/private/op_radacc.f90:274-308`): `g` and `f(1:kk)`.
#[must_use]
pub fn interp(
    kk: usize,
    rossl: &[[f32; 4]; 4],
    gaml: &[[[f32; 4]; 4]],
    xi: f32,
    eta: f32,
) -> (f32, Vec<f32>) {
    let mut v = [0.0_f32; 4];
    for i in 0..4 {
        v[i] = fint(&rossl[i], eta);
    }
    let g = fint(&v, xi);
    let f = (0..kk)
        .map(|k2| {
            let mut v = [0.0_f32; 4];
            for i in 0..4 {
                v[i] = fint(&gaml[k2][i], eta);
            }
            fint(&v, xi)
        })
        .collect();
    (g, f)
}
