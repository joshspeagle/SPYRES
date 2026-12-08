// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of MESA 26.4.1 ADIPLS `nrkm` and `nrkme`, the
//! multi-region Newton-Raphson-Kantorovich boundary-value solver
//! (`adipls/adipack.c/adipls/nrkm.d.f`, `#171`, `#1301`).
//!
//! `nrkm` lays the `common/work/` array out in the arrays `q`, `f`, `h`,
//! `fd`, `hd`, `g`, `gp`, `gs`, `a`, `d` and `p`, and `nrkme` receives them
//! as separate dummy arguments, several of which overlay the same storage
//! (`g`, `gst` and `eb` share `w(lg)`; `gd` and `gp` share `w(lgp)`). The
//! overlay is semantic, so this port keeps one workspace `Vec` with the
//! upstream offsets. The array `p` is held in its own growable `Vec`
//! because it is the last array of the workspace and upstream only checks
//! its extent against `nrkwsp` once that value is non-zero.
//!
//! The `common/nrmchk/` and `common/stps81/` values are carried in
//! [`NrkmState`]. `ncfac` and `irsdif` are never assigned anywhere in
//! ADIPLS, so they hold the zero of static common storage. `write`
//! diagnostics are not reproduced; every error exit sets `v[0] = 0` as
//! upstream does.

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
    clippy::neg_cmp_op_on_partial_ord,
    clippy::cast_lossless,
    clippy::type_complexity
)]

use crate::error::AdiplsError;
use crate::gensr::leqsd;
use spyres_math::libm_log10;

/// Single-precision `1.0e-10` promoted to double (`nrkm.d.f:743` and
/// `nrkm.d.f:778`).
const SP_1E_10: f64 = 1.0e-10_f32 as f64;
/// Single-precision `1.e-35` promoted to double (`nrkm.d.f:802`).
const SP_1E_35: f64 = 1.0e-35_f32 as f64;
/// Length of `common/cntfct/ phi(10)` (`nrkm.d.f:152`).
const PHI_LEN: usize = 10;

/// Common-block values shared with the caller (`common/nrmchk/` and
/// `common/stps81/`).
#[derive(Debug, Clone, PartialEq)]
pub struct NrkmState {
    /// Workspace size in use (`nrkwsp`, called `nnww` elsewhere). Zero means
    /// the size is not checked; `nrkm` then stores the size it needed.
    /// Upstream tests `nrkwsp.gt.0` (`nrkm.d.f:368,547,612`), so a negative
    /// value set through `nnww` is also "unset" there and is overwritten
    /// with `nrkwsa`; `usize` cannot hold it, which is unobservable with the
    /// default `nnww = 0`.
    pub nrkwsp: usize,
    /// Contraction-factor flag (`ncfac`); never set in ADIPLS, so zero.
    pub ncfac: i32,
    /// Difference-residual flag (`irsdif`); never set in ADIPLS, so zero.
    pub irsdif: i32,
    /// `common/cntfct/ phi(10)`.
    pub phi: [f64; PHI_LEN],
    /// Words of `p` used (`lpmax`).
    pub lpmax: usize,
    /// Workspace words needed (`nrkwsa`).
    pub nrkwsa: usize,
    /// Total number of variables over all regions (`nvrtot`).
    pub nvrtot: usize,
}

impl Default for NrkmState {
    fn default() -> Self {
        Self {
            nrkwsp: 0,
            ncfac: 0,
            irsdif: 0,
            phi: [0.0_f64; PHI_LEN],
            lpmax: 0,
            nrkwsa: 0,
            nvrtot: 0,
        }
    }
}

/// Dimensions a boundary-condition call returns for the current region
/// (`km`, `ii`, `kk`, `nn` of `nrkm.d.f:195-196`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NrkmBcOut {
    /// Number of conditions at the start of the region (`km`).
    pub km: usize,
    /// Number of equations in the region (`ii`).
    pub ii: usize,
    /// Number of parameters in the region (`kk`).
    pub kk: usize,
    /// Number of mesh points in the region (`nn`).
    pub nn: usize,
}

/// Boundary-condition callback:
/// `bc(x1, x2, y1, y2, zk1, zk2, ap, aq, g, gs, ia, n, nu)`. `g` and `gs`
/// (leading dimension `ia`) are zero except where the callback sets them.
pub type NrkmBc<'a> = dyn FnMut(
        f64,
        f64,
        &[f64],
        &[f64],
        &[f64],
        &[f64],
        &[f64],
        &[f64],
        &mut [f64],
        &mut [f64],
        usize,
        usize,
        usize,
    ) -> NrkmBcOut
    + 'a;

/// Right-hand-side callback:
/// `rhs(x, y, zk, ap, aq, f, fd, h, d, ia, n, nu)`.
pub type NrkmRhs<'a> = dyn FnMut(
        f64,
        &[f64],
        &[f64],
        &[f64],
        &[f64],
        &mut [f64],
        &mut [f64],
        &mut [f64],
        &mut [f64],
        usize,
        usize,
        usize,
    ) + 'a;

/// Integer dimensions of an [`nrkm`] call.
#[derive(Debug, Clone, Copy)]
pub struct NrkmDims {
    /// Maximum number of equations over the regions (`ii`).
    pub ii: usize,
    /// Maximum number of parameters over the regions (`kk`).
    pub kk: usize,
    /// Number of regions (`nr`).
    pub nr: usize,
    /// Number of integral constraints (`ki`).
    pub ki: usize,
    /// Total number of mesh points (`nn`).
    pub nn: usize,
    /// Leading dimension of `y` and `ea` (`id`).
    pub id: usize,
}

#[derive(Clone, Copy)]
struct Lay {
    iimax: usize,
    ik: usize,
    ik2: usize,
    kid: usize,
    lf: usize,
    lh: usize,
    lfd: usize,
    lhd: usize,
    lg: usize,
    lgp: usize,
    lgs: usize,
    la: usize,
    ld: usize,
    lp: usize,
}

impl Lay {
    fn new(ii: usize, kk: usize, nr: usize, ki: usize) -> Self {
        let ik = ii + kk;
        let ik1 = ik + 1;
        let ip = ii * ik1;
        let ik2 = ik + ik;
        let iiik = ii * ik;
        let iiik1 = ii + ik1;
        let kid = if ki == 0 { 1 } else { ki };
        // nrkm.d.f:92-103 (zero-based offsets)
        let lf = ip;
        let lh = lf + ii + ii;
        let lfd = lh + kid;
        let lhd = lfd + iiik + iiik;
        let lg = lhd + ki * ik1;
        let lgp = lg + ik2;
        let lgs = lgp + ik2 * ik2 + ik2;
        let listor = lgs + ik2 * ik2 + ik2;
        let la = listor + 7 * nr;
        let ld = la + ii * iiik1;
        let lp = ld + iiik + ii;
        Self {
            iimax: ii,
            ik,
            ik2,
            kid,
            lf,
            lh,
            lfd,
            lhd,
            lg,
            lgp,
            lgs,
            la,
            ld,
            lp,
        }
    }
    fn q(&self, i: usize, j: usize) -> usize {
        (j - 1) * self.iimax + i - 1
    }
    fn f(&self, i: usize, k: usize) -> usize {
        self.lf + (k - 1) * self.iimax + i - 1
    }
    fn fd(&self, i: usize, j: usize, k: usize) -> usize {
        self.lfd + ((k - 1) * self.ik + j - 1) * self.iimax + i - 1
    }
    fn g(&self, i: usize) -> usize {
        self.lg + i - 1
    }
    fn gd(&self, i: usize, j: usize) -> usize {
        self.lgp + (j - 1) * self.ik2 + i - 1
    }
    fn gs(&self, i: usize, j: usize) -> usize {
        self.lgs + (j - 1) * self.ik2 + i - 1
    }
    fn a(&self, i: usize, j: usize) -> usize {
        self.la + (j - 1) * self.iimax + i - 1
    }
    fn d(&self, i: usize, j: usize) -> usize {
        self.ld + (j - 1) * self.iimax + i - 1
    }
}

fn pset(p: &mut Vec<f64>, idx1: usize, val: f64) {
    if p.len() < idx1 {
        p.resize(idx1, 0.0);
    }
    p[idx1 - 1] = val;
}

fn pget(p: &[f64], idx1: usize) -> f64 {
    p.get(idx1 - 1).copied().unwrap_or(0.0)
}

/// Multi-region Newton-Raphson-Kantorovich solver (`nrkm`,
/// `adipls/adipack.c/adipls/nrkm.d.f:1-121`).
///
/// `x` holds the mesh of all regions end to end, `y(id, nn)` the solution
/// and `zk` the parameters. `ea(id, nr, 3)` returns the error estimates,
/// `det` the log determinant and `v` the variable permutation (a zero first
/// entry on return reports failure, as upstream). `ap` and `aq` are passed
/// through to the callbacks.
///
/// # Errors
///
/// [`AdiplsError::Solver`] where upstream would read past the end of `x` or
/// of `common/cntfct/ phi(10)`.
pub fn nrkm(
    x: &[f64],
    y: &mut [f64],
    zk: &mut [f64],
    ap: &[f64],
    aq: &[f64],
    rhs: &mut NrkmRhs<'_>,
    bc: &mut NrkmBc<'_>,
    dims: NrkmDims,
    ucy: f64,
    ea: &mut [f64],
    det: &mut f64,
    v: &mut [i64],
    state: &mut NrkmState,
) -> Result<(), AdiplsError> {
    let mut w = vec![0.0_f64; nrkme_workspace_len(&dims)];
    nrkme(
        x, y, zk, ap, aq, rhs, bc, dims, ucy, ea, det, v, state, &mut w,
    )
}

/// Length of the workspace `w` that [`nrkme`] needs for `dims` (`lp - 1` of
/// `adipls/adipack.c/adipls/nrkm.d.f:103`).
#[must_use]
pub fn nrkme_workspace_len(dims: &NrkmDims) -> usize {
    Lay::new(dims.ii, dims.kk, dims.nr, dims.ki).lp
}

/// Core of [`nrkm`] (`nrkme`, `adipls/adipack.c/adipls/nrkm.d.f:122-892`),
/// which `nrkm` calls after laying out its workspace `w` from `dims`
/// (`nrkm.d.f:92-121`).
///
/// # Errors
///
/// As [`nrkm`], and [`AdiplsError::Solver`] when `w` is shorter than
/// [`nrkme_workspace_len`].
#[allow(clippy::too_many_arguments)]
pub fn nrkme(
    x: &[f64],
    y: &mut [f64],
    zk: &mut [f64],
    ap: &[f64],
    aq: &[f64],
    rhs: &mut NrkmRhs<'_>,
    bc: &mut NrkmBc<'_>,
    dims: NrkmDims,
    ucy: f64,
    ea: &mut [f64],
    det: &mut f64,
    v: &mut [i64],
    st: &mut NrkmState,
    w: &mut [f64],
) -> Result<(), AdiplsError> {
    let lay = Lay::new(dims.ii, dims.kk, dims.nr, dims.ki);
    if w.len() < lay.lp {
        return Err(AdiplsError::Solver {
            routine: "nrkme",
            message: format!(
                "workspace of {} values is shorter than the {} the layout needs (nrkm.d.f:103)",
                w.len(),
                lay.lp
            ),
        });
    }
    let lp = lay.lp + 1;
    nrkme_core(
        x, y, zk, ap, aq, rhs, bc, dims, ucy, ea, det, v, st, w, lay, lp,
    )
}

/// Body of [`nrkme`]; `lay`, `w` and `lp` are the layout, the workspace and
/// its length plus one, as `nrkm` passes them.
#[allow(clippy::too_many_arguments)]
fn nrkme_core(
    x: &[f64],
    y: &mut [f64],
    zk: &mut [f64],
    ap: &[f64],
    aq: &[f64],
    rhs: &mut NrkmRhs<'_>,
    bc: &mut NrkmBc<'_>,
    dims: NrkmDims,
    ucy: f64,
    ea: &mut [f64],
    det: &mut f64,
    v: &mut [i64],
    st: &mut NrkmState,
    w: &mut [f64],
    lay: Lay,
    lp: usize,
) -> Result<(), AdiplsError> {
    let NrkmDims { nr, id, .. } = dims;
    let iimax = lay.iimax;
    let ikmax2 = lay.ik2;
    let yi = |i: usize, n: usize| (n - 1) * id + i - 1;
    let eai = |i: usize, r: usize, c: usize| {
        (i - 1) + (r - 1) * id + (c - 1) * id * nr
    };
    let mut p: Vec<f64> = Vec::new();
    let mut iorst = vec![0_usize; 7 * nr];
    let mut ipn: usize = 0;
    let mut iqs: usize = 0;
    let mut nqs: usize = 1;
    let mut nqf: usize = 1;
    let mut kqs: usize = 0;
    let mut kqs1: usize = 1;
    let mut kaprv: usize = 0;
    let mut iiprv: usize = 0;
    let mut ikprv: usize = 0;
    let mut iqsprv: usize = 0;
    let mut ikaprv: usize = 0;
    // The loop variables below carry their values between regions.
    let (mut ii, mut kk, mut nn) = (0_usize, 0_usize, 0_usize);
    let (mut ka, mut ik, mut ik1, mut ikka1, mut ika, mut ikka) =
        (0_usize, 0, 0, 0, 0, 0);
    let mut err = 0.0_f64;
    let mut inn: usize = 1;
    let mut in1: usize;
    let mut pii = 0.5_f64;
    let mut qii = 0.5_f64;
    let mut ka1: usize = 0;
    let fail = |v: &mut [i64], st: &mut NrkmState, ipn: usize| {
        v[0] = 0;
        st.lpmax = ipn;
    };

    for nnqq in 1..=nr {
        let kqspr1 = kqs1;
        kqs1 = kqs + 1;
        // nrkm.d.f:187-191
        for i in 1..=ikmax2 {
            for j in 1..=ikmax2 {
                w[lay.gs(i, j)] = 0.0;
            }
        }
        // nrkm.d.f:193-196
        let out = {
            let (lo, hi) = w.split_at_mut(lay.lgs);
            bc(
                x[nqf - 1],
                x[nqs - 1],
                &y[yi(1, nqf)..],
                &y[yi(1, nqs)..],
                &zk[kqspr1 - 1..],
                &zk[kqs1 - 1..],
                ap,
                aq,
                &mut lo[lay.lg..lay.lg + ikmax2],
                &mut hi[..ikmax2 * ikmax2],
                ikmax2,
                nqs,
                nnqq,
            )
        };
        let km = out.km;
        ii = out.ii;
        kk = out.kk;
        nn = out.nn;
        // nrkm.d.f:198-209 (`ki`, `kp` and `kip` are forced to zero)
        let kmapr = km + kaprv;
        let ka_i = kmapr as i64 - ikprv as i64;
        // nrkm.d.f:213-218 (`kab` is not formed: it only feeds loops that
        // run when `kp` or `kip` is non-zero, and both are zero)
        ik = ii + kk;
        ik1 = ik + 1;
        // nrkm.d.f:239-242
        if !(ka_i >= 0 && ka_i <= ii as i64) {
            v[0] = 0;
            return Ok(());
        }
        ka = ka_i as usize;
        ikka1 = ik1 - ka;
        ika = ii - ka;
        ikka = ik - ka;
        let n1 = nn - 1;
        let i1 = ii + 1;
        let kaprv1 = kaprv + 1;
        let ikprv1 = ikprv + 1;
        let kmapr1 = km + 1 + kaprv;
        let ikkapr = ikprv as i64 - kaprv as i64;
        let ikikp1 = ik1 + ikprv;
        ka1 = ka + 1;
        let kaik = ka * ik1;
        let _ = (kaik, n1);
        // nrkm.d.f:247-255
        for i in 1..=ii {
            let j = i + iqs;
            if v[j - 1] > 0 && v[j - 1] <= ii as i64 {
                continue;
            }
            v[j - 1] = i as i64;
        }
        // nrkm.d.f:258-260
        if st.ncfac != 1 {
            // Deferred #1372: phi(i+iqs) beyond phi(10) is undefined upstream.
            if iqs + ii > PHI_LEN {
                return Err(AdiplsError::Solver {
                    routine: "nrkm",
                    message: "phi(i+iqs) beyond common/cntfct/ phi(10) (nrkm.d.f:152, nrkm.d.f:259-260, deferred #1372)"
                        .to_string(),
                });
            }
            for i in 1..=ii {
                st.phi[i + iqs - 1] = 0.5;
            }
        }
        // nrkm.d.f:263-265
        nqf = nqs + nn - 1;
        let r = x[nqf - 1] - x[nqs - 1];
        if r == 0.0 {
            fail(v, st, ipn);
            return Ok(());
        }
        let cfct = st.ncfac != 1;
        if cfct {
            pii = 0.5;
            qii = 0.5;
        }
        // nrkm.d.f:278-284
        for j in 1..=ik {
            for i in 1..=ii {
                w[lay.fd(i, j, 1)] = 0.0;
            }
        }
        // nrkm.d.f:288-291
        call_rhs(
            &lay,
            w,
            rhs,
            x[nqs - 1],
            &y[yi(1, nqs)..],
            &zk[kqs1 - 1..],
            ap,
            aq,
            1,
            iimax,
            nqs,
            nnqq,
        );
        // nrkm.d.f:298-316
        for iu in 1..=km {
            w[lay.gd(iu, ikikp1)] = w[lay.g(iu)];
        }
        if iiprv != 0 {
            let j = iqsprv;
            for i in 1..=ikprv {
                let mut iv = i;
                if i <= iiprv {
                    iv = v[j + i - 1] as usize;
                }
                for iu in 1..=km {
                    w[lay.gd(iu, i)] = w[lay.gs(iu, iv)];
                }
            }
            if kaprv > 0 {
                for iu in 1..=km {
                    for it in kaprv1..=ikprv1 {
                        let mut wd = 0.0_f64;
                        for ial in 1..=kaprv {
                            wd += w[lay.gd(iu, ial)]
                                * w[lay.q(ikaprv + ial, it - kaprv)];
                        }
                        let mut j2 = it;
                        if it == ikprv1 {
                            j2 = ikikp1;
                        }
                        let gi = lay.gd(iu, j2);
                        w[gi] += wd;
                    }
                }
            }
        }
        // nrkm.d.f:318-324
        for i in 1..=ik {
            let mut iv = i;
            if i <= ii {
                iv = v[i + iqs - 1] as usize;
            }
            let is = i + ikprv;
            let ivs = iv + ikprv;
            for iu in 1..=km {
                w[lay.gd(iu, is)] = w[lay.gs(iu, ivs)];
            }
        }
        // nrkm.d.f:327-335
        if km != 0 {
            let cerr = {
                let ld = ikmax2;
                let split = kmapr * ld;
                let (lo, hi) = w[lay.lgp..].split_at_mut(split);
                leqsd(&mut lo[kaprv * ld..], hi, km, ikka1, ld, ld)
            };
            err = cerr.abs();
            if err == 0.0 {
                fail(v, st, ipn);
                return Ok(());
            }
            *det = libm_log10(err);
        } else {
            *det = 0.0;
        }
        // nrkm.d.f:339-342
        let n2 = nqs + 1;
        let n3 = nqs + 2;
        // Deferred #1372: x(nqs+2) beyond the mesh is undefined upstream.
        if n3 > x.len() {
            return Err(AdiplsError::Solver {
                routine: "nrkm",
                message: "x(nqs+2) beyond the mesh (nrkm.d.f:340-342, deferred #1372)"
                    .to_string(),
            });
        }
        let mut hn = (x[n2 - 1] - x[nqs - 1]) / 6.0_f64;
        let mut hn1 = (x[n3 - 1] - x[n2 - 1]) / 6.0_f64;
        // nrkm.d.f:362-368
        if ikkapr > 0 {
            let ikkapr = ikkapr as usize;
            for it in kmapr1..=ikikp1 {
                for i in 1..=ikkapr {
                    pset(&mut p, i + ipn, -w[lay.gd(i, it)]);
                }
                ipn += ikkapr;
            }
            if st.nrkwsp > 0 && ipn + lp > st.nrkwsp {
                st.nrkwsa = ipn + lp;
                v[0] = 0;
                st.lpmax = ipn;
                return Ok(());
            }
        }
        // nrkm.d.f:370-387
        if ka > 0 {
            ipn += ika;
            for it in kmapr1..=ikikp1 {
                for ial in 1..=ka {
                    let wd = -w[lay.gd(ial + ikkapr as usize, it)];
                    w[lay.q(ika + ial, it - kmapr)] = wd;
                    pset(&mut p, ial + ipn, wd);
                }
                ipn += ii;
            }
            ipn -= ika;
        } else {
            ipn += ii * ikka1;
        }
        // nrkm.d.f:405-406
        inn = 1;
        in1 = 2;
        // nrkm.d.f:408-578
        let nqf1 = nqf - 1;
        for n in nqs..=nqf1 {
            let np1 = n + 1;
            let dx = 6.0_f64 * hn;
            if r * dx <= 0.0 {
                // label 408
                v[0] = 0;
                st.lpmax = ipn;
                return Ok(());
            }
            hn = hn1;
            if n + 3 <= nqf {
                hn1 = (x[n + 2] - x[n + 1]) / 6.0_f64;
            }
            // nrkm.d.f:449-453
            for i in 1..=ik {
                for j in 1..=ii {
                    w[lay.fd(j, i, in1)] = 0.0;
                }
            }
            call_rhs(
                &lay,
                w,
                rhs,
                x[np1 - 1],
                &y[yi(1, np1)..],
                &zk[kqs1 - 1..],
                ap,
                aq,
                in1,
                iimax,
                np1,
                nnqq,
            );
            // nrkm.d.f:459-461
            for i in 1..=ii {
                let iv = v[i + iqs - 1] as usize;
                w[lay.g(i)] = y[yi(iv, n)] - y[yi(iv, np1)];
            }
            // nrkm.d.f:470-487
            for i in 1..=ii {
                let iv = v[i + iqs - 1] as usize;
                if !cfct {
                    // Deferred #1372: phi(iv + iqs) beyond phi(10) is undefined upstream.
                    pii = *st.phi.get(iv + iqs - 1).ok_or_else(|| AdiplsError::Solver {
                        routine: "nrkm",
                        message: "phi(iv+iqs) beyond common/cntfct/ phi(10) (nrkm.d.f:470-487, deferred #1372)".to_string(),
                    })?;
                    qii = 1.0_f64 - pii;
                }
                for j in 1..=ii {
                    let jv = v[j + iqs - 1] as usize;
                    w[lay.a(i, j)] = dx * qii * w[lay.fd(iv, jv, inn)];
                    w[lay.d(i, j)] = dx * pii * w[lay.fd(iv, jv, in1)];
                }
                let ai = lay.a(i, i);
                w[ai] += 1.0;
                let di = lay.d(i, i);
                w[di] -= 1.0;
                if i1 <= ik {
                    for k in i1..=ik {
                        w[lay.d(i, k)] = dx
                            * (qii * w[lay.fd(iv, k, inn)]
                                + pii * w[lay.fd(iv, k, in1)]);
                    }
                }
                w[lay.d(i, ik1)] = dx
                    * (qii * w[lay.f(iv, inn)] + pii * w[lay.f(iv, in1)])
                    + w[lay.g(i)];
            }
            // nrkm.d.f:489-498: `resdif` is an empty callback upstream
            // (user_adi.c.d.f:11-13), so `irsdif = 1` changes nothing.
            // nrkm.d.f:500-524
            for i in 1..=ii {
                if ka != 0 {
                    for m in i1..=ik1 {
                        let mut wd = 0.0_f64;
                        for ial in 1..=ka {
                            wd +=
                                w[lay.a(i, ial)] * w[lay.q(ika + ial, m - ka)];
                        }
                        let di = lay.d(i, m);
                        w[di] += wd;
                    }
                    if ika != 0 {
                        for j in 1..=ika {
                            let mut wd = 0.0_f64;
                            for ial in 1..=ka {
                                wd += w[lay.a(i, ial)] * w[lay.q(ika + ial, j)];
                            }
                            let ai = lay.a(i, j + ka);
                            w[ai] += wd;
                            // `a(i,j+ka)=wd+a(i,j+ka)` adds in the same order
                        }
                    }
                }
                for m in 1..=ik1 {
                    w[lay.a(i, ii + m)] = w[lay.d(i, m)];
                }
            }
            // nrkm.d.f:532-536
            let cerr = {
                let (lo, hi) = w.split_at_mut(lay.ld);
                leqsd(
                    &mut lo[lay.la + ka * iimax..],
                    &mut hi[ka * iimax..],
                    ii,
                    ikka1,
                    iimax,
                    iimax,
                )
            };
            err = cerr.abs();
            if err == 0.0 {
                // label 403
                v[0] = 0;
                st.lpmax = ipn;
                return Ok(());
            }
            *det += libm_log10(err);
            // nrkm.d.f:537-547
            for nu in ka1..=ik1 {
                for i in 1..=ii {
                    let wd = -w[lay.d(i, nu)];
                    w[lay.q(i, nu - ka)] = wd;
                    pset(&mut p, i + ipn, wd);
                }
                ipn += ii;
            }
            st.nrkwsa = ipn + lp;
            if st.nrkwsp > 0 && ipn + lp > st.nrkwsp {
                // label 410
                v[0] = 0;
                st.lpmax = ipn;
                return Ok(());
            }
            // nrkm.d.f:575-577
            std::mem::swap(&mut inn, &mut in1);
        }
        // nrkm.d.f:583-599
        if nnqq == nr {
            continue;
        }
        iorst[7 * (nnqq - 1)] = ii;
        iorst[7 * (nnqq - 1) + 1] = kk;
        iorst[7 * (nnqq - 1) + 2] = ka;
        iorst[7 * (nnqq - 1) + 3] = nn;
        iorst[7 * (nnqq - 1) + 4] = iqs;
        iorst[7 * (nnqq - 1) + 5] = kqs;
        iorst[7 * (nnqq - 1) + 6] = nqs;
        iqsprv = iqs;
        iqs += ii;
        kqs += kk;
        nqs += nn;
        iiprv = ii;
        kaprv = ka;
        ikprv = ik;
        ikaprv = ika;
    }
    // nrkm.d.f:606-614
    st.lpmax = ipn;
    st.nvrtot = iqs + ii;
    st.nrkwsa = st.lpmax + lp;
    if st.nrkwsp == 0 {
        st.nrkwsp = st.nrkwsa;
    }
    // nrkm.d.f:619-671
    if ka == ik {
        *det += libm_log10(err);
    } else {
        for i in 1..=ikmax2 {
            for j in 1..=ikmax2 {
                w[lay.gs(i, j)] = 0.0;
            }
        }
        {
            let (lo, hi) = w.split_at_mut(lay.lgs);
            let _ = bc(
                x[nqf - 1],
                x[nqf - 1],
                &y[yi(1, nqf)..],
                &y[yi(1, nqf)..],
                &zk[kqs1 - 1..],
                &zk[kqs1 - 1..],
                ap,
                aq,
                &mut lo[lay.lg..lay.lg + ikmax2],
                &mut hi[..ikmax2 * ikmax2],
                ikmax2,
                nqf,
                nr + 1,
            );
        }
        for i in 1..=ik {
            let mut iv = i;
            if i <= ii {
                iv = v[iqs + i - 1] as usize;
            }
            for j in 1..=ikka {
                w[lay.gd(j + ka, i)] = w[lay.gs(j, iv)];
            }
        }
        for j in 1..=ikka {
            w[lay.gd(j + ka, ik1)] = w[lay.g(j)];
        }
        // nrkm.d.f:654-661
        if ka != 0 && ka1 <= ik {
            for m in ka1..=ik {
                for nu in ka1..=ik1 {
                    let mut wd = 0.0_f64;
                    for ial in 1..=ka {
                        wd -= w[lay.gd(m, ial)] * w[lay.d(ika + ial, nu)];
                    }
                    let gi = lay.gd(m, nu);
                    w[gi] += wd;
                }
            }
        }
        // nrkm.d.f:664-669
        let cerr = {
            let ld = ikmax2;
            let a_start = (ka1 - 1) * ld + ka1 - 1;
            let b_start = (ik1 - 1) * ld + ka1 - 1;
            let (lo, hi) = w[lay.lgp..].split_at_mut(b_start);
            leqsd(&mut lo[a_start..], hi, ikka, 1, ld, ld)
        };
        err = cerr.abs();
        if err == 0.0 {
            // label 404
            v[0] = 0;
            st.lpmax = ipn;
            return Ok(());
        }
        *det += libm_log10(err);
    }
    let gi = lay.gd(ik1, ik1);
    w[gi] = -1.0;
    let gi = lay.gd(ik1, 1);
    w[gi] = -1.0;
    // nrkm.d.f:679-812: back substitution, last region first
    for nnqq1 in 1..=nr {
        let nnqq = nr + 1 - nnqq1;
        if nnqq1 != 1 {
            ii = iorst[7 * (nnqq - 1)];
            kk = iorst[7 * (nnqq - 1) + 1];
            ka = iorst[7 * (nnqq - 1) + 2];
            nn = iorst[7 * (nnqq - 1) + 3];
            iqs = iorst[7 * (nnqq - 1) + 4];
            kqs = iorst[7 * (nnqq - 1) + 5];
            nqs = iorst[7 * (nnqq - 1) + 6];
            nqf = nqs + nn - 1;
            let ikt1 = ik1;
            let kat1 = ka1;
            ik = ii + kk;
            ik1 = ik + 1;
            let ikkat1 = ikka1;
            ka1 = ka + 1;
            ikka1 = ik1 - ka;
            ika = ii - ka;
            ikka = ik - ka;
            for nut in kat1..=ikt1 {
                w[lay.gd(nut, 1)] = w[lay.gd(nut, inn)];
            }
            ipn -= ikka * ikkat1;
            for nu in ka1..=ik {
                let mut wd = 0.0_f64;
                let ia = ipn + nu - ka;
                for nut in kat1..=ikt1 {
                    wd +=
                        pget(&p, ia + (nut - kat1) * ikka) * w[lay.gd(nut, 1)];
                }
                w[lay.gd(nu, ik1)] = wd;
            }
            let gi = lay.gd(ik1, ik1);
            w[gi] = -1.0;
            let gi = lay.gd(ik1, 1);
            w[gi] = -1.0;
        }
        // nrkm.d.f:721-724
        for i in 1..=ii {
            w[lay.g(i)] = 0.0;
            for j in 1..=3 {
                ea[eai(i, nnqq, j)] = 0.0;
            }
        }
        // nrkm.d.f:727-733
        if kk != 0 {
            for k in 1..=kk {
                let j = k + kqs;
                let wd = w[lay.gd(ii + k, ik1)];
                w[lay.gd(ii + k, 1)] = wd;
                zk[j - 1] -= ucy * wd;
            }
        }
        // nrkm.d.f:734-748
        if ka < ii {
            for ia in ka1..=ii {
                let iva = v[ia + iqs - 1] as usize;
                let wa = w[lay.gd(ia, ik1)].abs();
                let mut wd = y[yi(iva, nqf)];
                wd -= ucy * w[lay.gd(ia, ik1)];
                let wb = wd.abs();
                ea[eai(iva, nnqq, 1)] = wa;
                w[lay.g(ia)] = wb;
                if !(wb < SP_1E_10) {
                    ea[eai(iva, nnqq, 2)] = wa / wb;
                    ea[eai(iva, nnqq, 3)] = nqf as f32 as f64;
                }
                y[yi(iva, nqf)] = wd;
            }
        }
        // nrkm.d.f:753-791
        inn = 1;
        in1 = ik1;
        for m in 1..=nn {
            let n = nqf + 1 - m;
            ipn -= ii * ikka1;
            for i in 1..=ii {
                let (j, k);
                if i <= ika {
                    k = n - 1;
                    if k < nqs {
                        continue;
                    }
                    j = i + ka;
                } else {
                    j = i - ika;
                    k = n;
                }
                let mut wd = 0.0_f64;
                let ia = i + ipn;
                for nu in ka1..=ik1 {
                    wd +=
                        pget(&p, ia + (nu - ka - 1) * ii) * w[lay.gd(nu, in1)];
                }
                let wa = wd.abs();
                let jv = v[j + iqs - 1] as usize;
                let cwb = y[yi(jv, k)] - ucy * wd;
                y[yi(jv, k)] = cwb;
                let mut wb = cwb.abs();
                ea[eai(jv, nnqq, 1)] += wa;
                let gj = lay.g(j);
                w[gj] += wb;
                if !(wb < SP_1E_10) {
                    wb = wa / wb;
                }
                if !(wb < ea[eai(jv, nnqq, 2)]) {
                    ea[eai(jv, nnqq, 2)] = wb;
                    ea[eai(jv, nnqq, 3)] = k as f32 as f64;
                }
                if i <= ika {
                    w[lay.gd(j, inn)] = wd;
                }
            }
            std::mem::swap(&mut inn, &mut in1);
        }
        // nrkm.d.f:799-810 (`ebmax` only feeds a `write`)
        for i in 1..=ii {
            let gi = lay.g(i);
            if w[gi] == 0.0 {
                w[gi] = SP_1E_35;
            }
        }
        for i in 1..=ii {
            let iv = v[i + iqs - 1] as usize;
            ea[eai(iv, nnqq, 1)] /= w[lay.g(i)];
        }
    }
    Ok(())
}

/// `call rhs(x, y, zk, ap, aq, f(1,plane), fd(1,1,plane), h, d, ia, n, nu)`.
fn call_rhs(
    lay: &Lay,
    w: &mut [f64],
    rhs: &mut NrkmRhs<'_>,
    xv: f64,
    y: &[f64],
    zk: &[f64],
    ap: &[f64],
    aq: &[f64],
    plane: usize,
    ia: usize,
    n: usize,
    nu: usize,
) {
    let (lo, d_hi) = w.split_at_mut(lay.ld);
    let (_q, mid) = lo.split_at_mut(lay.lf);
    let (f_all, rest) = mid.split_at_mut(lay.lh - lay.lf);
    let (h_all, rest) = rest.split_at_mut(lay.lfd - lay.lh);
    let (fd_all, _) = rest.split_at_mut(lay.lhd - lay.lfd);
    let _ = lay.kid;
    let iiik = lay.iimax * lay.ik;
    rhs(
        xv,
        y,
        zk,
        ap,
        aq,
        &mut f_all[(plane - 1) * lay.iimax..],
        &mut fd_all[(plane - 1) * iiik..],
        h_all,
        d_hi,
        ia,
        n,
        nu,
    );
}
