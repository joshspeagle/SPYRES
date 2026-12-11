// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of MESA 26.4.1 ADIPLS `nrkint` and its callbacks `bcnrk`,
//! `rhsnrm` and `bcnrm`, the integration driver that solves the oscillation
//! equations with the multi-region Newton-Raphson-Kantorovich solver
//! `nrkm` (`adipls/adipack.c/adipls/nrkint.c.d.f`, `#171`, `#1301`).
//!
//! Upstream keeps the mesh `x1`, the solution `y1`, the permutation `iv`,
//! the point counts of `common/cnrkrh/` and several scalars from one call to
//! the next (`save`), and `initnr = 0` reuses them. [`NrkintState`] holds
//! those values. The system order `ii` of `common/sysord/` is the `ii`
//! argument of `nrkint` at the only call site (`sigint.n.d.f:79`).
//!
//! Not reproduced: `write` diagnostics, the averaging of `ea` for the
//! printout (`nrkint.c.d.f:285-326`, which only feeds `write` statements),
//! and the `xin(n)` mesh check of `rhsnrm` (`nrkint.c.d.f:680-692`, a
//! diagnostic only).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::comparison_chain,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::cast_lossless,
    clippy::struct_excessive_bools
)]

use spyres_math::f_sqrt_mesa;

use crate::adipls_nrkm::{nrkm, NrkmBcOut, NrkmDims, NrkmState};
use crate::error::AdiplsError;
use crate::model::AmdlAa;
use crate::rhs::{
    adirhs, BcsDat, Cincnt, Cnrkbc, Cprcns, Csexpc, RhsDat, RotDat,
    ADIPLS_NNMAX,
};

/// Values `nrkint` keeps between calls (`save`, `common/cnrkrh/` and the
/// `ibcnrk`, `nnq1`, `nnq2` members of `common/cnrkbc/`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NrkintState {
    /// Mesh of the Newton-Raphson-Kantorovich problem (`x1`).
    pub x1: Vec<f64>,
    /// Solution on that mesh, leading dimension 4 (`y1`).
    pub y1: Vec<f64>,
    /// Variable permutation (`iv(8)`).
    pub iv: [i64; 8],
    /// Row of `y1` used to normalize (`icnorm`).
    pub icnorm: usize,
    /// Normalization point in the reduced mesh (`ncnor1`).
    pub ncnor1: i64,
    /// Mesh case (`imcase`).
    pub imcase: i32,
    /// `nibc` of the initialising call (`nibcc`).
    pub nibcc: i64,
    /// Start of the evanescent region (`nev1c`).
    pub nev1c: i64,
    /// Fitting point (`nfitc`).
    pub nfitc: i64,
    /// Number of points in the surface region (`nns`).
    pub nns: i64,
    /// Points up to the start of the evanescent region (`nev11`).
    pub nev11: i64,
    /// `nev11 + 1` (`nev12`).
    pub nev12: i64,
    /// Points up to the fitting point (`nfit11`).
    pub nfit11: i64,
    /// `nfit11 + 1` (`nfit12`).
    pub nfit12: i64,
    /// Points in the reduced mesh (`nns1`).
    pub nns1: i64,
    /// Mesh stride (`iasnc`).
    pub iasnc: i64,
    /// Boundary-condition case (`ibcnrk`).
    pub ibcnrk: i32,
    /// Points in the first region (`nnq1`).
    pub nnq1: usize,
    /// Points in the second region (`nnq2`).
    pub nnq2: usize,
    /// Solver state (`common/nrmchk/`, `common/stps81/`, `common/cntfct/`).
    pub nrkm: NrkmState,
}

/// Scalar arguments of [`nrkint`].
#[derive(Debug, Clone, Copy)]
pub struct NrkintArgs {
    /// Leading dimension of `y` (`iy`).
    pub iy: usize,
    /// First point at which the solution is computed (`nw1`).
    pub nw1: usize,
    /// First interior point (`nibc`).
    pub nibc: i64,
    /// Number of mesh points (`nn`).
    pub nn: i64,
    /// Start of the evanescent region (`nev1`).
    pub nev1: i64,
    /// Mesh stride (`iasn`).
    pub iasn: i64,
    /// System order (`ii`).
    pub ii: usize,
    /// One to initialise the mesh, zero to reuse it (`initnr`).
    pub initnr: i32,
    /// Fitting point (`nfit`).
    pub nfit: i64,
}

/// Outputs of [`nrkint`] that upstream returns through arguments.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NrkintOutput {
    /// Match determinant (`det`).
    pub det: f64,
    /// Always zero (`ddsol`, `nrkint.c.d.f:72`).
    pub ddsol: f64,
    /// Zero on success, `-1` on failure (`icry`).
    pub icry: i32,
    /// Normalization point after clipping (`ncnorm`).
    pub ncnorm: i64,
}

/// Common-block inputs read by [`nrkint`] and its callbacks.
pub struct NrkintCommon<'a> {
    /// `common/cnrkbc/`.
    pub cnrkbc: &'a Cnrkbc,
    /// `common/bcsdat/`.
    pub bcs: &'a BcsDat,
    /// `common/cprcns/`.
    pub cprcns: &'a Cprcns,
    /// `common/cincnt/`.
    pub cincnt: &'a Cincnt,
    /// Model arrays `aa(10, nn)`.
    pub aa: &'a AmdlAa,
    /// `common/rotdat/`.
    pub rot: &'a RotDat,
    /// `common/csexpc/`.
    pub csexpc: &'a Csexpc,
}

/// Mesh bookkeeping that `rhsnrm` reads from `common/cnrkrh/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RhsnrmMesh {
    /// `nibcc`.
    pub nibcc: i64,
    /// `nev1c`.
    pub nev1c: i64,
    /// `nfitc`.
    pub nfitc: i64,
    /// `nev11`.
    pub nev11: i64,
    /// `nev12`.
    pub nev12: i64,
    /// `nfit11`.
    pub nfit11: i64,
    /// `nfit12`.
    pub nfit12: i64,
    /// `iasnc`.
    pub iasnc: i64,
}

/// Right-hand side of the reduced-mesh problem (`rhsnrm`,
/// `adipls/adipack.c/adipls/nrkint.c.d.f:611-728`): `f = fd * y` with `fd`
/// from `adirhs` at model point `n` and `rhsdat.el1` set for the region.
/// `fd` has leading dimension `ia`; `n1` is the index in the reduced mesh.
///
/// # Errors
///
/// Propagates [`AdiplsError`] from `adirhs`.
pub fn rhsnrm(
    mesh: &RhsnrmMesh,
    xv: f64,
    yv: &[f64],
    f: &mut [f64],
    fd: &mut [f64],
    ia: usize,
    n1: usize,
    ii: usize,
    rhsdat: &mut RhsDat,
    aa: &AmdlAa,
    rot: &RotDat,
    cincnt: &Cincnt,
    csexpc: &Csexpc,
) -> Result<(), AdiplsError> {
    // nrkint.c.d.f:656-662
    let n1i = n1 as i64;
    let n = if n1i <= mesh.nev11 {
        mesh.nibcc + (n1i - 1) * mesh.iasnc
    } else if n1i <= mesh.nfit11 {
        mesh.nev1c + (n1i - mesh.nev12) * mesh.iasnc
    } else {
        mesh.nfitc + (n1i - mesh.nfit12) * mesh.iasnc
    };
    // `rhsnrm` is called from `sigout` (`itssol = 1`, `sigout.c.d.f:111`)
    // without a preceding `nrkint`, when the mesh of `common/cnrkrh/` is still
    // zero and `n = 0` (#1487). `aa(., 0)` of `common/rhsdat/` is the storage
    // before `aa(., 1)`: `anres, perfac, data(1:8)`, all defined, so upstream
    // runs on with those values. `xin(0)` lies before `common/xarra/` but
    // feeds only the diagnostic print at `nrkint.c.d.f:680`, which is not
    // reproduced. Any other `n < 1` is a mesh never set by `nrkint`.
    let alias_aa;
    let (aa, n) = if n == 0 {
        let mut one = AmdlAa::new_unset(1);
        let mut vals = vec![rhsdat.anres, rhsdat.perfac];
        vals.extend_from_slice(&rhsdat.data);
        for (i, v) in vals.iter().enumerate() {
            one.set_row(i + 1, vec![*v])?;
        }
        alias_aa = one;
        (&alias_aa, 1)
    } else if n < 1 {
        return Err(AdiplsError::Solver {
            routine: "rhsnrm",
            message: format!(
                "model index n = {n} < 0: the mesh of common/cnrkrh/ holds values never set by nrkint (nrkint.c.d.f:656-662, #1487)"
            ),
        });
    } else {
        (aa, n)
    };
    // nrkint.c.d.f:666-676
    if n1i <= mesh.nev11 {
        rhsdat.el1 = if cincnt.iplneq == 1 {
            rhsdat.el
        } else {
            rhsdat.el - 1.0
        };
    } else {
        rhsdat.el1 = 0.0;
    }
    // nrkint.c.d.f:694
    let mut fd4 = [[0.0_f64; 4]; 4];
    let mut finh = [0.0_f64; 8];
    adirhs(
        xv, &mut fd4, &mut finh, n as usize, aa, rhsdat, rot, cincnt, csexpc,
    )?;
    for j in 0..ii.min(4) {
        for i in 0..ii.min(4) {
            fd[j * ia + i] = fd4[i][j];
        }
    }
    // nrkint.c.d.f:708-712
    for i in 1..=ii {
        let mut sum = 0.0_f64;
        for j in 1..=ii {
            sum += fd[(j - 1) * ia + i - 1] * yv[j - 1];
        }
        f[i - 1] = sum;
    }
    Ok(())
}

/// Boundary conditions for one region of the single-region problem
/// (`bcnrk`, `adipls/adipack.c/adipls/nrkint.c.d.f:496-610`). `g` and `gd`
/// (leading dimension `ia`) are written; the returned dimensions are those
/// `bcnrk` sets (`ka`, `iis`, `kk`, `nn`), left at zero where it sets none.
#[must_use]
pub fn bcnrk(
    cbc: &[[f64; 4]; 4],
    ibcnrk: i32,
    nnq1: usize,
    ii: usize,
    y1: &[f64],
    y2: &[f64],
    g: &mut [f64],
    gd: &mut [f64],
    ia: usize,
    iq: usize,
) -> NrkmBcOut {
    let at = |i: usize, j: usize| (j - 1) * ia + i - 1;
    let mut out = NrkmBcOut::default();
    if ibcnrk != 2 {
        // eigenfrequency condition at outer boundary (nrkint.c.d.f:520-562)
        if iq != 2 {
            let ka = ii / 2;
            for i in 1..=ka {
                let mut sum = 0.0_f64;
                for j in 1..=ii {
                    gd[at(i, j)] = cbc[i - 1][j - 1];
                    sum += gd[at(i, j)] * y1[j - 1];
                }
                g[i - 1] = sum;
            }
            out.km = ka;
            out.ii = ii;
            out.kk = 0;
            out.nn = nnq1;
            return out;
        }
        g[0] = y2[0] - 1.0;
        gd[at(1, 1)] = 1.0;
        if ii == 2 {
            return out;
        }
        let mut sum = 0.0_f64;
        for j in 1..=ii {
            gd[at(2, j)] = cbc[3][j - 1];
            sum += gd[at(2, j)] * y2[j - 1];
        }
        g[1] = sum;
        return out;
    }
    // eigenfrequency condition at inner boundary (nrkint.c.d.f:570-608)
    if iq != 2 {
        let ka = ii / 2 - 1;
        out.km = ka;
        out.ii = ii;
        out.kk = 0;
        out.nn = nnq1;
        if ka == 0 {
            return out;
        }
        let mut sum = 0.0_f64;
        for j in 1..=ii {
            gd[at(1, j)] = cbc[1][j - 1];
            sum += gd[at(1, j)] * y1[j - 1];
        }
        g[0] = sum;
        return out;
    }
    g[0] = y2[0] - 1.0;
    gd[at(1, 1)] = 1.0;
    let kb = ii / 2;
    let mut i = 1;
    for i1 in 1..=kb {
        i += 1;
        let icbc = 2 + i1;
        let mut sum = 0.0_f64;
        for j in 1..=ii {
            gd[at(i, j)] = cbc[icbc - 1][j - 1];
            sum += gd[at(i, j)] * y2[j - 1];
        }
        g[i - 1] = sum;
    }
    out
}

/// Boundary conditions for the two-region problem (`bcnrm`,
/// `adipls/adipack.c/adipls/nrkint.c.d.f:729-855`).
#[must_use]
pub fn bcnrm(
    cbc: &[[f64; 4]; 4],
    nnq1: usize,
    nnq2: usize,
    ii: usize,
    y1: &[f64],
    y2: &[f64],
    g: &mut [f64],
    gd: &mut [f64],
    ia: usize,
    iq: usize,
) -> NrkmBcOut {
    let at = |i: usize, j: usize| (j - 1) * ia + i - 1;
    let mut out = NrkmBcOut::default();
    match iq {
        1 => {
            let ka = ii / 2;
            for i in 1..=ka {
                let mut sum = 0.0_f64;
                for j in 1..=ii {
                    gd[at(i, j)] = cbc[i - 1][j - 1];
                    sum += gd[at(i, j)] * y1[j - 1];
                }
                g[i - 1] = sum;
            }
            out.km = ka;
            out.ii = ii;
            out.kk = 0;
            out.nn = nnq1;
        }
        3 => {
            g[0] = y2[0] - 1.0;
            gd[at(1, 1)] = 1.0;
            let kb = ii / 2;
            for i in 1..=kb {
                let i1 = i + 1;
                let i2 = i + 2;
                let mut sum = 0.0_f64;
                for j in 1..=ii {
                    gd[at(i1, j)] = cbc[i2 - 1][j - 1];
                    sum += gd[at(i1, j)] * y2[j - 1];
                }
                g[i1 - 1] = sum;
            }
        }
        _ => {
            // `go to (10,50,20), iq` with iq = 2 (nrkint.c.d.f:766)
            out.ii = ii;
            out.kk = 0;
            out.km = ii - 1;
            out.nn = nnq2;
            for i in 1..=out.km {
                let mut i1 = i;
                if i > 1 {
                    i1 = i + 1;
                }
                g[i - 1] = y1[i1 - 1] - y2[i1 - 1];
                gd[at(i, i1)] = 1.0;
                gd[at(i, i1 + ii)] = -1.0;
            }
        }
    }
    out
}

/// Integrate the oscillation equations with `nrkm` (`nrkint`,
/// `adipls/adipack.c/adipls/nrkint.c.d.f:1-495`).
///
/// `x` is the model mesh and `y(iy, nn)` receives the solution; `zk`, `ap`
/// and `aq` are the unused parameter arrays of `nrkm`. `rhsdat.el1` is set
/// as `rhsnrm` does (`nrkint.c.d.f:666-676`).
///
/// # Errors
///
/// Propagates [`AdiplsError`] from `adirhs` and from `nrkm`.
pub fn nrkint(
    x: &[f64],
    y: &mut [f64],
    args: NrkintArgs,
    ncnorm_in: i64,
    rhsdat: &mut RhsDat,
    cm: &NrkintCommon<'_>,
    st: &mut NrkintState,
) -> Result<NrkintOutput, AdiplsError> {
    let NrkintArgs {
        iy,
        nw1,
        nibc,
        nn,
        nev1,
        iasn,
        ii,
        initnr,
        nfit,
    } = args;
    let mut out = NrkintOutput {
        det: 0.0,
        ddsol: 0.0,
        icry: 0,
        ncnorm: ncnorm_in,
    };
    // nrkint.c.d.f:80-84
    if nn + 2 > ADIPLS_NNMAX as i64 {
        out.icry = -1;
        return Ok(out);
    }
    let iy1: usize = 4;
    // nrkint.c.d.f:97-103
    st.ibcnrk = if nfit >= nn {
        1
    } else if nfit <= nibc {
        2
    } else {
        0
    };
    // nrkint.c.d.f:120
    let ncnorm = nibc.max((ncnorm_in).min(nn - 5));
    out.ncnorm = ncnorm;
    let cbc = &cm.cnrkbc.cbc;
    let isngsf = cm.cnrkbc.isngsf;
    let ibotb1 = cm.cnrkbc.ibotb1;
    let fcttbc = cm.bcs.fcttbc;
    if initnr != 0 {
        // nrkint.c.d.f:128-153
        st.nibcc = nibc;
        st.iasnc = iasn;
        let ifnev;
        if nev1 < nibc + 5 {
            ifnev = 0;
            st.nev1c = nibc;
            st.nev11 = 0;
            st.nev12 = 1;
        } else {
            ifnev = 1;
            st.nev1c = nev1;
            st.nev11 = (nev1 - nibc) / iasn + 1;
            st.nev12 = st.nev11 + 1;
        }
        let ifnfit;
        if st.ibcnrk != 0 || nfit == nev1 {
            ifnfit = 0;
            st.nfitc = st.nev1c;
            st.nfit11 = st.nev11;
            st.nfit12 = st.nev12;
        } else {
            ifnfit = 1;
            st.nfitc = nfit;
            st.nfit11 = (nfit - st.nev1c) / iasn + st.nev12;
            st.nfit12 = st.nfit11 + 1;
        }
        // nrkint.c.d.f:157-165
        st.imcase = match (ifnev != 0, ifnfit != 0) {
            (false, false) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (true, true) => 3,
        };
        // nrkint.c.d.f:169-173
        st.nns = if isngsf == 0 { nn } else { nn - 1 };
        // nrkint.c.d.f:177-183
        let ncnor1 = if ncnorm <= st.nev1c {
            (ncnorm - nibc) / iasn + 1
        } else if ncnorm <= st.nfitc {
            (ncnorm - nev1) / iasn + st.nev12
        } else {
            (ncnorm - nfit) / iasn + st.nfit12
        };
        st.ncnor1 = ncnor1;
        // nrkint.c.d.f:185-194
        st.nns1 = (st.nns - st.nfitc) / iasn + st.nfit12;
        if st.ibcnrk == 0 {
            st.nnq1 = st.nfit11 as usize;
            st.nnq2 = (st.nns1 - st.nfit12 + 1) as usize;
        } else {
            st.nnq1 = st.nns1 as usize;
        }
        // nrkint.c.d.f:201-218
        let nns1 = st.nns1 as usize;
        st.x1 = vec![0.0_f64; nns1];
        st.y1.resize(iy1 * nns1, 0.0);
        for n1 in 1..=st.nns1 {
            let xv = if n1 <= st.nev11 {
                let n = nibc + (n1 - 1) * iasn;
                x[n as usize - 1]
            } else if n1 == st.nev12 && st.nev11 > 0 {
                st.x1[st.nev11 as usize - 1] + cm.cprcns.epsprc
            } else if n1 <= st.nfit11 {
                let n = st.nev1c + (n1 - st.nev12) * iasn;
                x[n as usize - 1]
            } else if n1 == st.nfit12 && st.nfit11 > 0 {
                st.x1[st.nfit11 as usize - 1]
            } else {
                let n = st.nfitc + (n1 - st.nfit12) * iasn;
                x[n as usize - 1]
            };
            st.x1[n1 as usize - 1] = xv;
            for i in 1..=ii {
                st.y1[(n1 as usize - 1) * iy1 + i - 1] = 0.0;
            }
        }
        // nrkint.c.d.f:228-249
        if ibotb1 != 1 || fcttbc >= 0.5 {
            for i in 1..=ii {
                st.iv[i - 1] = i as i64;
            }
        } else if ii == 4 {
            out.icry = -1;
            return Ok(out);
        } else {
            st.iv[0] = 2;
            st.iv[1] = 1;
        }
        if st.ibcnrk == 0 {
            for i in 1..=ii {
                st.iv[i + ii - 1] = i as i64;
            }
        }
        // nrkint.c.d.f:253-257
        st.icnorm = if ibotb1 != 1 || fcttbc <= 0.5 { 1 } else { 2 };
    }
    // nrkint.c.d.f:263-283
    let nns1 = st.nns1 as usize;
    let ucy = 1.0_f64;
    let mesh = RhsnrmMesh {
        nibcc: st.nibcc,
        nev1c: st.nev1c,
        nfitc: st.nfitc,
        nev11: st.nev11,
        nev12: st.nev12,
        nfit11: st.nfit11,
        nfit12: st.nfit12,
        iasnc: st.iasnc,
    };
    let (ibcnrk, nnq1, nnq2) = (st.ibcnrk, st.nnq1, st.nnq2);
    let cbc_c = *cbc;
    let mut rhs_err: Option<AdiplsError> = None;
    let nr = if ibcnrk != 0 { 1 } else { 2 };
    {
        let aa = cm.aa;
        let rot = cm.rot;
        let cincnt = cm.cincnt;
        let csexpc = cm.csexpc;
        let mut rhs_cb = |xv: f64,
                          yv: &[f64],
                          _zk: &[f64],
                          _ap: &[f64],
                          _aq: &[f64],
                          f: &mut [f64],
                          fd: &mut [f64],
                          _h: &mut [f64],
                          _d: &mut [f64],
                          ia: usize,
                          n1: usize,
                          _iq: usize| {
            if rhs_err.is_some() {
                return;
            }
            if let Err(e) = rhsnrm(
                &mesh, xv, yv, f, fd, ia, n1, ii, rhsdat, aa, rot, cincnt,
                csexpc,
            ) {
                rhs_err = Some(e);
            }
        };
        let mut bc_cb = |_x1: f64,
                         _x2: f64,
                         y1: &[f64],
                         y2: &[f64],
                         _zk1: &[f64],
                         _zk2: &[f64],
                         _ap: &[f64],
                         _aq: &[f64],
                         g: &mut [f64],
                         gs: &mut [f64],
                         ia: usize,
                         _n: usize,
                         iq: usize| {
            if ibcnrk != 0 {
                bcnrk(&cbc_c, ibcnrk, nnq1, ii, y1, y2, g, gs, ia, iq)
            } else {
                bcnrm(&cbc_c, nnq1, nnq2, ii, y1, y2, g, gs, ia, iq)
            }
        };
        let mut ea = vec![0.0_f64; 100];
        let mut detnrk = 0.0_f64;
        let mut zk: [f64; 1] = [0.0];
        let mut v = st.iv;
        let dims = NrkmDims {
            ii,
            kk: 0,
            nr,
            ki: 0,
            nn: nns1,
            id: iy1,
        };
        let mut nstate = std::mem::take(&mut st.nrkm);
        let x1 = st.x1.clone();
        let res = nrkm(
            &x1,
            &mut st.y1,
            &mut zk,
            &[],
            &[],
            &mut rhs_cb,
            &mut bc_cb,
            dims,
            ucy,
            &mut ea,
            &mut detnrk,
            &mut v,
            &mut nstate,
        );
        st.nrkm = nstate;
        st.iv = v;
        res?;
    }
    if let Some(e) = rhs_err {
        return Err(e);
    }
    // nrkint.c.d.f:307
    if st.iv[0] == 0 {
        out.icry = -1;
        return Ok(out);
    }
    let y1at = |i: usize, n: usize| (n - 1) * iy1 + i - 1;
    // nrkint.c.d.f:340-400
    if ibcnrk != 0 {
        let mut det = 0.0_f64;
        let mut snrm = 0.0_f64;
        let (nbc, icbc) = if ibcnrk == 1 { (nns1, 3) } else { (1, 1) };
        // `y1(i, ncnor1)` is read at `nrkint.c.d.f:342-344`. With `ncnorm`
        // past `nev1c` and `nfit` past `ncnorm` (or `ncnorm` past the
        // reduced mesh) the index lies outside `y1`, so upstream reads other
        // `common/worksp/` memory (#1495).
        if st.ncnor1 < 1 || st.ncnor1 > st.nns1 {
            return Err(AdiplsError::Solver {
                routine: "nrkint",
                message: format!(
                    "normalization point ncnor1 = {} lies outside the reduced mesh 1..={} (nrkint.c.d.f:177-183, :342-344, #1495)",
                    st.ncnor1, st.nns1
                ),
            });
        }
        let ncnor1 = st.ncnor1 as usize;
        for i in 1..=ii {
            snrm += st.y1[y1at(i, ncnor1)] * st.y1[y1at(i, ncnor1)];
            det += cbc[icbc - 1][i - 1] * st.y1[y1at(i, nbc)];
        }
        out.det = det / f_sqrt_mesa(snrm);
    } else {
        let d0 = st.y1[y1at(st.icnorm, 1)];
        if d0 == 0.0 {
            out.icry = -1;
            return Ok(out);
        }
        out.det = (st.y1[y1at(2, st.nfit11 as usize)]
            - st.y1[y1at(2, st.nfit12 as usize)])
            / d0;
    }
    // nrkint.c.d.f:411-427
    for n1 in 1..=st.nns1 {
        let n = if n1 < st.nev11 {
            nibc + (n1 - 1) * iasn
        } else if n1 >= st.nev12 && n1 < st.nfit11 {
            st.nev1c + (n1 - st.nev12) * iasn
        } else if n1 >= st.nfit12 {
            st.nfitc + (n1 - st.nfit12) * iasn
        } else {
            0
        };
        if n > 0 {
            for i in 1..=ii {
                y[(n as usize - 1) * iy + i - 1] = st.y1[y1at(i, n1 as usize)];
            }
        }
    }
    // nrkint.c.d.f:443-462
    if cm.cnrkbc.isngbt != 0 {
        for i in 1..=ii {
            let mut sum = 0.0_f64;
            for j in 1..=ii {
                sum += cm.cnrkbc.cavc[i - 1][j - 1]
                    * y[(nibc as usize - 1) * iy + j - 1];
            }
            y[(nw1 - 1) * iy + i - 1] = sum;
        }
    }
    if isngsf != 0 {
        for i in 1..=ii {
            let mut sum = 0.0_f64;
            for j in 1..=ii {
                sum += cm.cnrkbc.cavs[i - 1][j - 1]
                    * y[(st.nns as usize - 1) * iy + j - 1];
            }
            y[(nn as usize - 1) * iy + i - 1] = sum;
        }
    }
    Ok(out)
}
