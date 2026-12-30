// SPDX-License-Identifier: GPL-3.0-or-later
//! The element-diffusion operator over one step (`#2225`): the classes'
//! mass fractions in a column of cells move by the face fluxes of MESA's
//! discretisation (`get1_dx_dt`, `diffusion.f90:1449-1534`), integrated
//! over the step.
//!
//! MESA's flux of class `i` at a face is `GT_i X_face,i + sum_j X_face,i
//! SIG_ij / X_face,j (C_j(k) - C_j(k-1))`, which is not linear in the mass
//! fractions: the face coefficients (advective velocities and the
//! concentration diffusion matrix, from [`super::face_velocities`]), the
//! cells' concentration factors `C/X` and the ratios `X_face,i / X_face,j`
//! all depend on them. All three are computed once, at the start of the
//! call, and held; only then is the flux linear and the column a
//! block-tridiagonal linear system `dX/dt = L X`. The ratio `X_face,i /
//! X_face,j` changes fastest where a class falls steeply (the core edge,
//! he3). MESA instead evaluates everything again at each stage of its
//! Rosenbrock solver; the error of holding them is measured against the
//! same discretisation converged with everything recomputed (`#2225`).
//!
//! The system is integrated by TR-BDF2 (`gamma = 2 - sqrt 2`) in equal
//! substeps: L-stable and second order, and both of its stages solve with
//! the same matrix `I - gamma h L / 2`, which is factored once per call.
//!
//! Conservation: each class's mass moves only between neighbouring cells,
//! and no flux crosses the column's ends. At each face the most abundant
//! class takes minus the sum of the others' fluxes, so the classes' fluxes
//! sum to zero for any composition and `sum_i X_i` keeps its value. After
//! the step, a negative mass fraction is raised to zero at the expense of
//! its cell's most abundant class, and the class's mass so added is taken
//! back from its positive cells (see [`Advanced::clipped`]).
//!
//! Layouts: cells `0..n` of the column, outermost first; face `k` lies
//! between cells `k - 1` and `k` (faces `1..n`); per-cell class vectors
//! are row-major `(n, nc)`. Units are CGS.

use std::sync::Arc;

use spyres_next_num::MathPolicy;

use super::{
    face_composition, face_velocities_with_rad, CellComposition, FaceControls,
    FaceError, FaceState, PairCoefficients,
};
use crate::consts::{AMU, BOLTZM, M_SUN, PI, Q_ELECTRON};
use crate::dense::{lu_factor, lu_factor_n, lu_solve, lu_solve_n};

/// Smallest `X_face` in a flux's denominator (`smallX`,
/// `diffusion.f90:1486`).
const SMALL_X: f64 = 1e-20;

/// The structure of a column of cells and the classes' particles, held
/// fixed over the step.
#[derive(Debug, Clone, PartialEq)]
pub struct Column {
    /// Particle masses (amu): the classes, then the electrons.
    pub a: Vec<f64>,
    /// Cell masses (g), length `n`.
    pub dm: Vec<f64>,
    /// Face masses `dm_bar` (g), length `n`; entry `k` is face `k`, entry
    /// 0 unused.
    pub dm_bar: Vec<f64>,
    /// Face interpolation weights of the inner cell, `alfa_k = dm_{k-1} /
    /// (dm_k + dm_{k-1})` from the cells' masses before any merging of the
    /// column's outermost cell (`setup_struct_info`); entry 0 unused.
    pub alfa: Vec<f64>,
    /// Cell temperatures (K).
    pub t: Vec<f64>,
    /// Cell densities (g cm^-3).
    pub rho: Vec<f64>,
    /// Cell electron degeneracy `eta`; face `k` takes cell `k`'s, as MESA.
    pub eta: Vec<f64>,
    /// Cell plasma coupling `gam` (`micro.f90:480`); face `k` takes cell
    /// `k`'s, as MESA.
    pub gam: Vec<f64>,
    /// Face radii (cm), face `k` the outer face of cell `k`.
    pub r_face: Vec<f64>,
    /// Cell mid radii (cm).
    pub r_mid: Vec<f64>,
    /// Face `d ln P / dm`, `d ln T / dm`, `d ln rho / dm` (g^-1).
    pub dlnp_dm: Vec<f64>,
    /// See [`Column::dlnp_dm`].
    pub dlnt_dm: Vec<f64>,
    /// See [`Column::dlnp_dm`].
    pub dlnrho_dm: Vec<f64>,
    /// Face gravity (cm s^-2).
    pub grav: Vec<f64>,
    /// Face limit coefficients in `[0, 1]`; a face at 0 carries no flux.
    pub limit_coeff: Vec<f64>,
    /// Mass above face `k` within the column (g).
    pub xm: Vec<f64>,
    /// Typical charges per cell and class, `(n, nc)`.
    pub charge: Vec<f64>,
    /// The star's step (s), for MESA's velocity limit.
    pub star_dt: f64,
    /// `diffusion_AD_dm_full_on` (`Msun`, `-1` default: off).
    pub ad_dm_full_on: f64,
    /// `diffusion_AD_dm_full_off` (`Msun`, `-1` default: off).
    pub ad_dm_full_off: f64,
    /// `diffusion_AD_boost_factor` (`0` default: off).
    pub ad_boost_factor: f64,
    /// `diffusion_upwind_abs_v_limit` (`cm s^-1`, `1e99` default: off).
    pub upwind_abs_v_limit: f64,
    /// Optional per-face radiative accelerations (`(n, nc)`, `cm s^-2`;
    /// empty when radiative levitation is off).
    pub rad_accel: Vec<f64>,
}

impl Column {
    /// Number of cells.
    #[must_use]
    pub fn len(&self) -> usize {
        self.dm.len()
    }

    /// Whether the column has no cells.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.dm.is_empty()
    }

    fn nc(&self) -> usize {
        self.a.len() - 1
    }
}

/// The column's linear flux operator: per face `k`, the flux of class `i`
/// is `sum_j p[k][i][j] X_j(k) + q[k][i][j] X_j(k - 1)` (g s^-1, positive
/// outward), so that `dm_k dX(k)/dt = F(k + 1) - F(k)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Linear {
    nc: usize,
    dm: Vec<f64>,
    /// `(n, nc, nc)`, row-major per face; face 0 unused.
    p: Vec<f64>,
    /// See [`Linear::p`].
    q: Vec<f64>,
}

impl Linear {
    /// The operator extrapolated from `prev` (one call earlier, on the
    /// same cells) to `self + r (self - prev)`. The majority rows of both
    /// make the classes' fluxes sum to zero, so the combination does too.
    ///
    /// # Panics
    ///
    /// When the two have different shapes.
    #[must_use]
    pub fn extrapolated(&self, prev: &Self, r: f64) -> Self {
        assert_eq!(self.p.len(), prev.p.len(), "operator shapes");
        let ex = |a: &[f64], b: &[f64]| -> Vec<f64> {
            a.iter().zip(b).map(|(&c, &p)| c + r * (c - p)).collect()
        };
        Self {
            nc: self.nc,
            dm: self.dm.clone(),
            p: ex(&self.p, &prev.p),
            q: ex(&self.q, &prev.q),
        }
    }

    /// The flux blocks `(p, q)`, each `(n, nc, nc)` row-major per face.
    #[must_use]
    pub fn blocks(&self) -> (&[f64], &[f64]) {
        (&self.p, &self.q)
    }

    /// From flux blocks `(p, q)` (each `(n, nc, nc)`) and cell masses.
    ///
    /// # Panics
    ///
    /// When the lengths do not match.
    #[must_use]
    pub fn from_blocks(
        nc: usize,
        dm: Vec<f64>,
        p: Vec<f64>,
        q: Vec<f64>,
    ) -> Self {
        assert_eq!(p.len(), dm.len() * nc * nc, "operator shapes");
        assert_eq!(q.len(), p.len(), "operator shapes");
        Self { nc, dm, p, q }
    }

    /// The class fluxes at face `k` (g s^-1, outward) for mass fractions
    /// `x` (`(n, nc)`).
    #[must_use]
    pub fn flux(&self, x: &[f64], k: usize) -> Vec<f64> {
        let nc = self.nc;
        let b = k * nc * nc;
        (0..nc)
            .map(|i| {
                let mut f = 0.0;
                for j in 0..nc {
                    f += self.p[b + i * nc + j] * x[k * nc + j]
                        + self.q[b + i * nc + j] * x[(k - 1) * nc + j];
                }
                f
            })
            .collect()
    }

    /// `L x`: the rates of change of the mass fractions (s^-1).
    #[must_use]
    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; x.len()];
        self.apply_into(x, &mut out);
        out
    }

    /// [`Self::apply`] into `out` (overwritten).
    fn apply_into(&self, x: &[f64], out: &mut [f64]) {
        if self.nc == 8 {
            self.apply_fixed::<8>(x, out);
            return;
        }
        let (n, nc) = (self.dm.len(), self.nc);
        out.fill(0.0);
        for k in 1..n {
            let b = k * nc * nc;
            for i in 0..nc {
                let mut f = 0.0;
                for j in 0..nc {
                    f += self.p[b + i * nc + j] * x[k * nc + j]
                        + self.q[b + i * nc + j] * x[(k - 1) * nc + j];
                }
                out[k * nc + i] -= f / self.dm[k];
                out[(k - 1) * nc + i] += f / self.dm[k - 1];
            }
        }
    }

    /// [`Self::apply_into`] for `NC` classes, the same operations in the
    /// same order.
    fn apply_fixed<const NC: usize>(&self, x: &[f64], out: &mut [f64]) {
        let n = self.dm.len();
        out.fill(0.0);
        for k in 1..n {
            let b = k * NC * NC;
            let p = &self.p[b..b + NC * NC];
            let q = &self.q[b..b + NC * NC];
            let xk = &x[k * NC..(k + 1) * NC];
            let xm = &x[(k - 1) * NC..k * NC];
            let mut f = [0.0_f64; NC];
            for j in 0..NC {
                for i in 0..NC {
                    f[i] += p[i * NC + j] * xk[j] + q[i * NC + j] * xm[j];
                }
            }
            let (dk, dm1) = (self.dm[k], self.dm[k - 1]);
            for i in 0..NC {
                out[k * NC + i] -= f[i] / dk;
                out[(k - 1) * NC + i] += f[i] / dm1;
            }
        }
    }
}

/// The face coefficients of a column from the face kernel: per face the
/// classes' advective velocities (cm s^-1) and the concentration diffusion
/// matrix `sigma_lnc` (g cm^-1 s^-1 per unit `d ln C / dr`, as
/// [`super::FaceVelocities`]). Face 0 and faces without diffusion are zero.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceCoefficients {
    nc: usize,
    /// `(n, nc)`.
    v: Vec<f64>,
    /// `(n, nc, nc)`, row-major per face.
    sigma: Vec<f64>,
}

impl FaceCoefficients {
    /// From its parts: advective velocities `(n, nc)` and `sigma_lnc`
    /// `(n, nc, nc)`.
    ///
    /// # Panics
    ///
    /// When the lengths do not match.
    #[must_use]
    pub fn from_parts(nc: usize, v: Vec<f64>, sigma: Vec<f64>) -> Self {
        assert_eq!(v.len() * nc, sigma.len(), "coefficient shapes");
        Self { nc, v, sigma }
    }

    /// Its parts: advective velocities `(n, nc)` and `sigma_lnc`
    /// `(n, nc, nc)`.
    #[must_use]
    pub fn parts(&self) -> (&[f64], &[f64]) {
        (&self.v, &self.sigma)
    }

    /// The coefficients extrapolated from `prev` (one call earlier) to
    /// `self + r (self - prev)`; an entry whose extrapolation would change
    /// its sign is held at its present value.
    ///
    /// # Panics
    ///
    /// When the two have different shapes.
    #[must_use]
    pub fn extrapolated(&self, prev: &Self, r: f64) -> Self {
        assert_eq!(self.v.len(), prev.v.len(), "coefficient shapes");
        let ex = |a: &[f64], b: &[f64]| -> Vec<f64> {
            a.iter()
                .zip(b)
                .map(|(&c, &p)| {
                    let e = c + r * (c - p);
                    if e * c > 0.0 {
                        e
                    } else {
                        c
                    }
                })
                .collect()
        };
        Self {
            nc: self.nc,
            v: ex(&self.v, &prev.v),
            sigma: ex(&self.sigma, &prev.sigma),
        }
    }
}

/// Runs the face kernel at every face of the column for the classes' mass
/// fractions `x` (`(n, nc)`), one face per task on the engine's pool. This
/// is the expensive part of the operator (a "kernel pass").
///
/// # Errors
///
/// When a face's Burgers system is singular.
pub fn face_coefficients<M, P>(
    col: &Arc<Column>,
    x: &[f64],
    ctl: &Arc<FaceControls>,
    pairs: &P,
) -> Result<FaceCoefficients, FaceError>
where
    M: MathPolicy,
    P: PairCoefficients + Clone + Send + Sync + 'static,
{
    let (n, nc) = (col.len(), col.nc());
    let x = Arc::new(x.to_vec());
    let (c2, x2, ctl2, pairs2) = (
        Arc::clone(col),
        Arc::clone(&x),
        Arc::clone(ctl),
        pairs.clone(),
    );
    let faces = spyres_next_micro::pool::map_chunks(
        spyres_next_micro::pool::global(),
        n.saturating_sub(1),
        move |c| face_kernel::<M, P>(&c2, &x2, &ctl2, &pairs2, c + 1),
    );
    let mut v = vec![0.0; n * nc];
    let mut sigma = vec![0.0; n * nc * nc];
    for (c, f) in faces.into_iter().enumerate() {
        let k = c + 1;
        if let Some((vk, sk)) =
            f.map_err(|e| FaceError(format!("face {k}: {}", e.0)))?
        {
            v[k * nc..(k + 1) * nc].copy_from_slice(&vk);
            sigma[k * nc * nc..(k + 1) * nc * nc].copy_from_slice(&sk);
        }
    }
    Ok(FaceCoefficients { nc, v, sigma })
}

/// Builds the column's linear flux operator from the face coefficients at
/// `x` (one kernel pass) and assembles it at the same `x`.
///
/// # Errors
///
/// As [`face_coefficients`].
pub fn linearise<M, P>(
    col: &Arc<Column>,
    x: &[f64],
    ctl: &Arc<FaceControls>,
    pairs: &P,
) -> Result<Linear, FaceError>
where
    M: MathPolicy,
    P: PairCoefficients + Clone + Send + Sync + 'static,
{
    let fc = face_coefficients::<M, P>(col, x, ctl, pairs)?;
    Ok(assemble(col, &fc, x))
}

/// The geometry and composition of face `k` at `x`.
fn face_state(
    col: &Column,
    x: &[f64],
    k: usize,
) -> (
    CellComposition,
    CellComposition,
    super::FaceComposition,
    f64,
) {
    let nc = col.nc();
    let a = &col.a;
    let cell = |c: usize| {
        CellComposition::new(
            &x[c * nc..(c + 1) * nc],
            &col.charge[c * nc..(c + 1) * nc],
            a,
        )
    };
    let (outer, inner) = (cell(k - 1), cell(k));
    let alfa = col.alfa[k];
    let rho = alfa * col.rho[k] + (1.0 - alfa) * col.rho[k - 1];
    let r = col.r_face[k];
    let area_rho = 4.0 * PI * r * r * rho;
    let comp = face_composition(
        &outer,
        &inner,
        a,
        alfa,
        area_rho / col.dm_bar[k],
        area_rho * col.dlnrho_dm[k],
    );
    (outer, inner, comp, area_rho)
}

/// The face kernel at face `k`: its advective velocities and `sigma_lnc`,
/// or `None` for a face without diffusion.
#[allow(clippy::type_complexity)]
fn face_kernel<M: MathPolicy, P: PairCoefficients>(
    col: &Column,
    x: &[f64],
    ctl: &FaceControls,
    pairs: &P,
    k: usize,
) -> Result<Option<(Vec<f64>, Vec<f64>)>, FaceError> {
    if col.limit_coeff[k] <= 0.0 {
        return Ok(None);
    }
    let (comp, state) = face_input(col, x, k);
    let nc = col.nc();
    let rad = (!col.rad_accel.is_empty())
        .then(|| &col.rad_accel[k * nc..(k + 1) * nc]);
    let v =
        face_velocities_with_rad::<M>(&col.a, &comp, &state, ctl, pairs, rad)?;
    Ok(Some((v.v_advection, v.sigma_lnc)))
}

/// The composition and structure the face kernel takes at face `k`.
fn face_input(
    col: &Column,
    x: &[f64],
    k: usize,
) -> (super::FaceComposition, FaceState) {
    let (_, _, comp, area_rho) = face_state(col, x, k);
    let alfa = col.alfa[k];
    let beta = 1.0 - alfa;
    let state = FaceState {
        t: alfa * col.t[k] + beta * col.t[k - 1],
        rho: alfa * col.rho[k] + beta * col.rho[k - 1],
        eta: col.eta[k],
        grav: col.grav[k],
        dln_t_dr: area_rho * col.dlnt_dm[k],
        limit_coeff: col.limit_coeff[k],
        xm: col.xm[k],
        dr: col.r_mid[k - 1] - col.r_mid[k],
        dt: col.star_dt,
        gam: col.gam[k],
    };
    (comp, state)
}

/// The total velocities and the electric field at one face, for MESA's
/// white-dwarf sedimentation heating.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceField {
    /// Total velocity per class (cm s^-1, outward positive; MESA's
    /// `v_total`, stored as `edv`).
    pub v_total: Vec<f64>,
    /// Electric field (statvolt cm^-1, MESA's `E_field`) from the CGS
    /// solve's coefficients (`diffusion_support.f90:149-161`).
    pub e_field: f64,
}

/// [`FaceField`] at every face `1..n` of the column for the classes' mass
/// fractions `x` (`(n, nc)`); `None` at face 0 and at faces without
/// diffusion (`limit_coeff <= 0`). MESA's electric field from the CGS
/// solve: `(k T dlnT/dr e_at + amu g e_ap + sum_j k T e_ax_j (dC_j/dr /
/// C_j + dln n_e/dr)) / e` over the classes `j`
/// (`diffusion_support.f90:151-160`).
///
/// # Errors
///
/// When a face's Burgers system is singular.
pub fn face_fields<M, P>(
    col: &Column,
    x: &[f64],
    ctl: &FaceControls,
    pairs: &P,
) -> Result<Vec<Option<FaceField>>, FaceError>
where
    M: MathPolicy,
    P: PairCoefficients,
{
    (0..col.len())
        .map(|k| {
            if k == 0 {
                Ok(None)
            } else {
                face_field::<M, P>(col, x, ctl, pairs, k)
            }
        })
        .collect()
}

/// [`FaceField`] at face `k >= 1` of the column (`None` without
/// diffusion there).
///
/// # Errors
///
/// When the face's Burgers system is singular.
pub fn face_field<M, P>(
    col: &Column,
    x: &[f64],
    ctl: &FaceControls,
    pairs: &P,
    k: usize,
) -> Result<Option<FaceField>, FaceError>
where
    M: MathPolicy,
    P: PairCoefficients,
{
    if col.limit_coeff[k] <= 0.0 {
        return Ok(None);
    }
    let (comp, state) = face_input(col, x, k);
    let nc = col.nc();
    let rad = (!col.rad_accel.is_empty())
        .then(|| &col.rad_accel[k * nc..(k + 1) * nc]);
    let v =
        face_velocities_with_rad::<M>(&col.a, &comp, &state, ctl, pairs, rad)
            .map_err(|e| FaceError(format!("face {k}: {}", e.0)))?;
    let e_field = electric_field(&comp, &state, &v);
    Ok(Some(FaceField {
        v_total: v.v_total,
        e_field,
    }))
}

/// MESA's electric field (statvolt cm^-1) at a face from the CGS solve's
/// coefficients `v.e_apr`, `v.e_ax`, the face's composition and state:
/// `(k T dlnT/dr e_at + amu g e_ap + sum_j k T e_ax_j (dC_j/dr / C_j +
/// dln n_e/dr)) / e` over the classes `j` (`diffusion_support.f90:151-160`).
#[must_use]
pub fn electric_field(
    comp: &super::FaceComposition,
    state: &FaceState,
    v: &super::FaceVelocities,
) -> f64 {
    let nc = comp.x.len() - 1;
    let kt = BOLTZM * state.t;
    let mut e =
        kt * state.dln_t_dr * v.e_apr[1] + AMU * state.grav * v.e_apr[0];
    for j in 0..nc {
        e += kt * v.e_ax[j] * (comp.dc_dr[j] / comp.c[j] + comp.dlnne_dr);
    }
    e / Q_ELECTRON
}

/// `e E / (amu g)`: the electric force on a unit charge in units of the
/// gravity on one atomic mass unit, `A / Z` for a single ion species in a
/// strongly degenerate plasma (the check of MESA's `wd_diffusion`,
/// `run_star_extras.f90:87-101`). `e_field` in statvolt cm^-1, `grav` in
/// cm s^-2.
#[must_use]
pub fn e_over_amu_g(e_field: f64, grav: f64) -> f64 {
    Q_ELECTRON * e_field / (AMU * grav)
}

/// The column's linear flux operator from face coefficients `fc`, with the
/// composition factors (face `X_i / X_j`, face and cell `C/X`, the
/// majority class) taken at `x` (`(n, nc)`). No kernel pass.
#[must_use]
pub fn assemble(col: &Column, fc: &FaceCoefficients, x: &[f64]) -> Linear {
    let (n, nc) = (col.len(), col.nc());
    let nn = nc * nc;
    let mut p = vec![0.0; n * nn];
    let mut q = vec![0.0; n * nn];
    for k in 1..n {
        if col.limit_coeff[k] <= 0.0 {
            continue;
        }
        let (pk, qk) =
            (&mut p[k * nn..(k + 1) * nn], &mut q[k * nn..(k + 1) * nn]);
        face_blocks(col, fc, x, k, pk, qk);
    }
    Linear {
        nc,
        dm: col.dm.clone(),
        p,
        q,
    }
}

/// The flux blocks of face `k`: MESA's face flux (`get1_dx_dt`) with the
/// face coefficients `fc` and the composition factors at `x`, the
/// majority class's row replaced by minus the sum of the others'.
fn face_blocks(
    col: &Column,
    fc: &FaceCoefficients,
    x: &[f64],
    k: usize,
    p: &mut [f64],
    q: &mut [f64],
) {
    let nc = col.nc();
    let (outer, inner, comp, area_rho) = face_state(col, x, k);
    let alfa = col.alfa[k];
    let beta = 1.0 - alfa;
    let v = &fc.v[k * nc..(k + 1) * nc];
    let sigma = &fc.sigma[k * nc * nc..(k + 1) * nc * nc];
    // MESA's flux at the face (get1_flow_coeffs, get1_dx_dt):
    // F_i = GT_i X_face,i + sum_j X_face,i SIG_ij / X_face,j * dC_j,
    // GT_i = 4 pi r^2 rho v_i, SIG_ij = (4 pi r^2 rho)^2 / dm_bar *
    // sigma_ij / (C/X)_face,j, dC_j = (C/X)_j(k) X_j(k) - (C/X)_j(k-1)
    // X_j(k-1).
    let sig_c = area_rho * area_rho / col.dm_bar[k];
    // Artificial diffusion (`diffusion_support.f90:207-225`).
    let ad_off = col.ad_dm_full_off * M_SUN;
    let ad_face = if col.ad_boost_factor > 0.0 && col.xm[k] < ad_off {
        let mut sigmax = 0.0_f64;
        for j in 0..nc {
            let s = sig_c * sigma[j * nc + j] / comp.c_div_x[j];
            if s > sigmax {
                sigmax = s;
            }
        }
        let mut ad = col.ad_boost_factor * sigmax;
        let ad_on = col.ad_dm_full_on * M_SUN;
        if col.xm[k] > ad_on {
            ad *= (col.xm[k] - ad_off) / (ad_on - ad_off);
        }
        ad
    } else {
        0.0
    };
    let cdx = |c: &CellComposition, j: usize| c.c[j] / c.x[j];
    for i in 0..nc {
        let gt = area_rho * v[i];
        // Upwind advection above `diffusion_upwind_abs_v_limit`
        // (`diffusion.f90:1601-1613`).
        if v[i].abs() >= col.upwind_abs_v_limit {
            if gt > 0.0 {
                p[i * nc + i] += gt;
            } else {
                q[i * nc + i] += gt;
            }
        } else {
            p[i * nc + i] += gt * alfa;
            q[i * nc + i] += gt * beta;
        }
        for j in 0..nc {
            let sig = sig_c * sigma[i * nc + j] / comp.c_div_x[j];
            let mut coeff = comp.x[i] * sig / comp.x[j].max(SMALL_X);
            if i == j {
                coeff += ad_face;
            }
            p[i * nc + j] += coeff * cdx(&inner, j);
            q[i * nc + j] -= coeff * cdx(&outer, j);
        }
    }
    let major = (0..nc)
        .max_by(|&i, &j| comp.x[i].total_cmp(&comp.x[j]))
        .unwrap_or(0);
    for j in 0..nc {
        let (mut sp, mut sq) = (0.0, 0.0);
        for i in (0..nc).filter(|&i| i != major) {
            sp += p[i * nc + j];
            sq += q[i * nc + j];
        }
        p[major * nc + j] = -sp;
        q[major * nc + j] = -sq;
    }
}

/// What a call of [`advance`] did.
#[derive(Debug, Clone, PartialEq)]
pub struct Advanced {
    /// Substeps taken.
    pub substeps: usize,
    /// Per class, the mass raised where its mass fraction went negative
    /// (g), taken back from the same class in its other cells.
    pub clipped: Vec<f64>,
}

/// The diffusion failed: a singular block of the step's matrix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdvanceError(pub String);

/// Advances the mass fractions `x` (`(n, nc)`) by `dt` (s) under `lin` in
/// `substeps` equal TR-BDF2 substeps.
///
/// # Errors
///
/// When a block of `I - gamma h L / 2` is singular.
pub fn advance(
    lin: &Linear,
    x: &mut [f64],
    dt: f64,
    substeps: usize,
) -> Result<Advanced, AdvanceError> {
    let (adv, _) = advance_keeping(lin, x, dt, substeps, None)?;
    Ok(adv)
}

/// [`advance`], also returning, when `keep` is `Some(j)`, the composition
/// after the first `j` substeps with negative mass fractions removed as
/// at the end: the same as [`advance`] over `j * dt / substeps` in `j`
/// substeps, bit for bit, without a second factorisation.
fn advance_keeping(
    lin: &Linear,
    x: &mut [f64],
    dt: f64,
    substeps: usize,
    keep: Option<usize>,
) -> Result<(Advanced, Option<Vec<f64>>), AdvanceError> {
    let (n, nc) = (lin.dm.len(), lin.nc);
    let substeps = substeps.max(1);
    #[allow(clippy::cast_precision_loss)]
    let h = dt / substeps as f64;
    let gamma = 2.0 - core::f64::consts::SQRT_2;
    let w = gamma * h / 2.0;
    let sys = BlockTridiagonal::factor(lin, w)?;
    let (c1, c2) = (
        1.0 / (gamma * (2.0 - gamma)),
        (1.0 - gamma) * (1.0 - gamma) / (gamma * (2.0 - gamma)),
    );
    let mut kept = None;
    let mut y = vec![0.0; n * nc];
    for s in 0..substeps {
        if keep == Some(s) {
            let mut xk = x.to_vec();
            restore_positivity(&lin.dm, &mut xk, nc);
            kept = Some(xk);
        }
        lin.apply_into(x, &mut y);
        for (yi, xi) in y.iter_mut().zip(x.iter()) {
            *yi = xi + w * *yi;
        }
        sys.solve(&mut y);
        for (xi, yi) in x.iter_mut().zip(&y) {
            *xi = c1 * yi - c2 * *xi;
        }
        sys.solve(x);
    }
    let clipped = restore_positivity(&lin.dm, x, nc);
    Ok((Advanced { substeps, clipped }, kept))
}

/// [`StepControls::scale`] of the defaults, chosen on the 1.5 solar mass
/// star (`#2225`).
pub const SCALE_DEFAULT: f64 = 0.1;

/// Controls of [`step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepControls {
    /// Tolerance on the estimated error of a sub-call: per class, the
    /// largest change between the frozen and the midpoint result over the
    /// larger of the class's largest change in the sub-call and
    /// [`Self::scale`] times its largest start mass fraction.
    pub tol: f64,
    /// TR-BDF2 substeps per sub-call (rounded up to an even count).
    pub substeps: usize,
    /// The predicted midpoint composition is held at or above this
    /// fraction of a cell's start value, so that a class that drains
    /// within the sub-call is not linearised at zero.
    pub floor: f64,
    /// Most accepted sub-calls before the step fails
    /// (`diffusion_steps_hard_limit` when set from an inlist; rejected
    /// sub-calls are bounded separately by
    /// `max_sub_calls.saturating_mul(2).max(64)`).
    pub max_sub_calls: usize,
    /// Length of the first sub-call as a fraction of the step; a value
    /// outside `(0, 1)` (or not finite) means the whole step. A caller
    /// carries [`Stepped::next`] from its previous step here (`#2225`).
    pub first: f64,
    /// Floor on the change an error is measured against, as a fraction of
    /// the class's largest start mass fraction in the column: with
    /// `scale * tol = 1e-3`, an error below 1e-3 of a class's abundance
    /// never rejects a sub-call, however small the class's change
    /// (`#2225`). 0: the change alone.
    pub scale: f64,
}

impl StepControls {
    /// The defaults: tolerance 1e-2, 8 substeps, floor 0.1, at most 64
    /// sub-calls, the first over the whole step (`#2225`).
    #[must_use]
    pub const fn default_controls() -> Self {
        Self {
            tol: 1e-2,
            substeps: 8,
            floor: 0.1,
            max_sub_calls: 64,
            first: 1.0,
            scale: SCALE_DEFAULT,
        }
    }
}

/// What a call of [`step`] did.
#[derive(Debug, Clone, PartialEq)]
pub struct Stepped {
    /// Kernel passes made.
    pub passes: usize,
    /// Face kernels evaluated over all passes (work counter).
    pub faces: usize,
    /// TR-BDF2 substeps taken over all advances, accepted or not (work
    /// counter).
    pub substeps: usize,
    /// Sub-calls accepted.
    pub sub_calls: usize,
    /// Sub-calls retried with a shorter length.
    pub rejected: usize,
    /// Largest accepted error estimate.
    pub est: f64,
    /// Per class, the mass moved by the positivity step (g), summed over
    /// the accepted sub-calls.
    pub clipped: Vec<f64>,
    /// The sub-call length the controller proposes after the last accepted
    /// sub-call, as a fraction of the step (may exceed 1): the next step's
    /// [`StepControls::first`].
    pub next: f64,
}

/// The step failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepError {
    /// A face kernel failed.
    Face(FaceError),
    /// The step's matrix was singular.
    Advance(AdvanceError),
    /// The error control did not finish within its accepted sub-calls.
    SubCalls(usize),
    /// The error control exceeded its rejected sub-call guard.
    Rejected(usize),
    /// A non-finite value (which quantity, sub-call, cell or face and
    /// class): in the start composition, a sub-call's start or midpoint
    /// coefficients, its frozen or midpoint results or its predicted
    /// midpoint. Not retried: nothing suggests a shorter sub-call cures it.
    NonFinite(String),
}

/// The first non-finite entry of `x` (`(n, nc)`) as `(cell, class)`.
fn first_non_finite(x: &[f64], nc: usize) -> Option<(usize, usize)> {
    x.iter()
        .position(|v| !v.is_finite())
        .map(|p| (p / nc, p % nc))
}

/// The first non-finite face coefficient as `(face, class)`.
fn non_finite_coefficient(
    fc: &FaceCoefficients,
    nc: usize,
) -> Option<(usize, usize)> {
    if let Some(p) = fc.v.iter().position(|v| !v.is_finite()) {
        return Some((p / nc, p % nc));
    }
    fc.sigma
        .iter()
        .position(|v| !v.is_finite())
        .map(|p| (p / (nc * nc), (p % (nc * nc)) / nc))
}

/// Floors each class of the kept midpoint `xh` at `floor` times its start
/// value in `x` and renormalises each cell (both `[n * nc]`, mass fractions
/// of the classes).
fn floor_midpoint(xh: &mut [f64], x: &[f64], nc: usize, floor: f64) {
    for (xhk, xk) in xh.chunks_exact_mut(nc).zip(x.chunks_exact(nc)) {
        let mut sum = 0.0;
        for (v, &x0) in xhk.iter_mut().zip(xk) {
            *v = v.max(floor * x0);
            sum += *v;
        }
        for v in xhk.iter_mut() {
            *v /= sum;
        }
    }
}

/// The error estimate of one sub-call: per class, the largest change between
/// the frozen run `xf` and the midpoint run `xm`, over the larger of the
/// largest change of `xm` from the start `x` and `scale` times the class's
/// largest start mass fraction (all `[n * nc]`); the maximum over classes.
fn class_estimate(
    x: &[f64],
    xf: &[f64],
    xm: &[f64],
    nc: usize,
    scale: f64,
) -> f64 {
    let n = x.len() / nc;
    let mut est: f64 = 0.0;
    for i in 0..nc {
        let (mut big, mut diff, mut most) = (0.0_f64, 0.0_f64, 0.0_f64);
        for k in 0..n {
            big = big.max((xm[k * nc + i] - x[k * nc + i]).abs());
            diff = diff.max((xm[k * nc + i] - xf[k * nc + i]).abs());
            most = most.max(x[k * nc + i]);
        }
        est = est.max(diff / big.max(scale * most).max(1e-14));
    }
    est
}

/// Advances `x` (`(n, nc)`) by `dt` (s) with error control: sub-calls of
/// adaptive length, each with coefficients at its start (frozen) and at a
/// predicted midpoint, the midpoint result kept when the two agree within
/// `sc.tol`. The first sub-call spans `sc.first` of the step (the whole
/// step outside `(0, 1)`); [`Stepped::next`] is the length proposed for
/// the next step. A rejected sub-call is retried shorter, reusing its
/// start coefficients. The substeps per sub-call are `sc.substeps` rounded up
/// to an even count (at least 2). A column of fewer than two cells has no
/// face: `x` is left as it is and nothing is counted.
///
/// A non-finite value in the start composition, the start or midpoint
/// coefficients, the frozen or midpoint results or the predicted midpoint
/// (checked before the midpoint floor, which would hide it) is
/// [`StepError::NonFinite`]. Only the start checks are reachable from
/// outside: a non-finite column quantity shows first in the start
/// coefficients, the face kernel's Burgers factorisation refuses a
/// non-finite or zero pivot ([`StepError::Face`], naming the face), and a
/// finite non-singular system with finite inputs gives finite
/// coefficients and finite results. The checks after the first kernel
/// pass are therefore defensive and untested.
///
/// # Errors
///
/// As [`StepError`].
///
/// # Panics
///
/// Only on a broken internal invariant: the start coefficients are set
/// before use, and the frozen run keeps its state at half its (even)
/// substeps.
pub fn step<M, P>(
    col: &Arc<Column>,
    x: &mut [f64],
    dt: f64,
    ctl: &Arc<FaceControls>,
    pairs: &P,
    sc: &StepControls,
) -> Result<Stepped, StepError>
where
    M: MathPolicy,
    P: PairCoefficients + Clone + Send + Sync + 'static,
{
    let (n, nc) = (col.len(), col.nc());
    // An even count, so that the predicted midpoint is the frozen run's
    // state after half of its substeps.
    let sub = sc.substeps.max(2).div_ceil(2) * 2;
    let mut out = Stepped {
        passes: 0,
        faces: 0,
        substeps: 0,
        sub_calls: 0,
        rejected: 0,
        est: 0.0,
        clipped: vec![0.0; nc],
        next: 1.0,
    };
    if n < 2 {
        return Ok(out);
    }
    if let Some((k, i)) = first_non_finite(x, nc) {
        return Err(StepError::NonFinite(format!(
            "start composition: class {i} at cell {k} is {}",
            x[k * nc + i]
        )));
    }
    let first = if sc.first > 0.0 && sc.first < 1.0 {
        sc.first
    } else {
        1.0
    };
    let (mut t, mut h) = (0.0, first * dt);
    let max_rejected = sc.max_sub_calls.saturating_mul(2).max(64);
    let mut fc0: Option<FaceCoefficients> = None;
    while t < dt {
        if out.sub_calls >= sc.max_sub_calls {
            return Err(StepError::SubCalls(sc.max_sub_calls));
        }
        if out.rejected >= max_rejected {
            return Err(StepError::Rejected(max_rejected));
        }
        h = h.min(dt - t);
        let call = out.sub_calls + out.rejected;
        if fc0.is_none() {
            let fc = face_coefficients::<M, P>(col, x, ctl, pairs)
                .map_err(StepError::Face)?;
            out.passes += 1;
            out.faces += n - 1;
            if let Some((k, i)) = non_finite_coefficient(&fc, nc) {
                return Err(StepError::NonFinite(format!(
                    "start coefficients of sub-call {call}: class {i} at face {k}"
                )));
            }
            fc0 = Some(fc);
        }
        let lin0 = assemble(col, fc0.as_ref().expect("set"), x);
        let mut xf = x.to_vec();
        let (_, xh) = advance_keeping(&lin0, &mut xf, h, sub, Some(sub / 2))
            .map_err(StepError::Advance)?;
        let mut xh = xh.expect("kept at half the sub-call");
        for (what, v) in [("frozen result", &xf), ("predicted midpoint", &xh)] {
            if let Some((k, i)) = first_non_finite(v, nc) {
                return Err(StepError::NonFinite(format!(
                    "{what} of sub-call {call}: class {i} at cell {k}"
                )));
            }
        }
        floor_midpoint(&mut xh, x, nc, sc.floor);
        let fch = face_coefficients::<M, P>(col, &xh, ctl, pairs)
            .map_err(StepError::Face)?;
        out.passes += 1;
        out.faces += n - 1;
        if let Some((k, i)) = non_finite_coefficient(&fch, nc) {
            return Err(StepError::NonFinite(format!(
                "midpoint coefficients of sub-call {call}: class {i} at face {k}"
            )));
        }
        out.substeps += 2 * sub;
        let lin_mid = assemble(col, &fch, &xh);
        let mut xm = x.to_vec();
        let adv =
            advance(&lin_mid, &mut xm, h, sub).map_err(StepError::Advance)?;
        if let Some((k, i)) = first_non_finite(&xm, nc) {
            return Err(StepError::NonFinite(format!(
                "midpoint result of sub-call {call}: class {i} at cell {k}"
            )));
        }
        let est = class_estimate(x, &xf, &xm, nc, sc.scale);
        if est <= sc.tol {
            x.copy_from_slice(&xm);
            t += h;
            out.sub_calls += 1;
            out.est = out.est.max(est);
            for i in 0..nc {
                out.clipped[i] += adv.clipped[i];
            }
            fc0 = None;
            h *= (0.9 * sc.tol / est.max(1e-300)).min(4.0);
        } else {
            out.rejected += 1;
            h *= (0.9 * sc.tol / est).max(0.2);
        }
    }
    out.next = h / dt;
    Ok(out)
}

/// Mass of each class in the column (g).
#[must_use]
pub fn class_masses(dm: &[f64], x: &[f64], nc: usize) -> Vec<f64> {
    let mut m = vec![0.0; nc];
    for (k, &d) in dm.iter().enumerate() {
        for i in 0..nc {
            m[i] += d * x[k * nc + i];
        }
    }
    m
}

/// Removes negative mass fractions keeping both each cell's `sum_i X_i`
/// and each class's mass in the column: a negative `X_i` is raised to
/// zero at the expense of the cell's most abundant class, and the mass of
/// class `i` so added is then taken back from its positive cells in
/// proportion to their mass of it, and given to those cells' most abundant
/// class. Returns the mass raised (g).
fn restore_positivity(dm: &[f64], x: &mut [f64], nc: usize) -> Vec<f64> {
    let n = dm.len();
    let major = |x: &[f64], k: usize| {
        (0..nc)
            .max_by(|&i, &j| x[k * nc + i].total_cmp(&x[k * nc + j]))
            .unwrap_or(0)
    };
    let mut raised = vec![0.0; nc];
    for i in 0..nc {
        let mut excess = 0.0;
        for k in 0..n {
            let v = x[k * nc + i];
            if v < 0.0 {
                let m = major(x, k);
                x[k * nc + m] += v;
                x[k * nc + i] = 0.0;
                excess -= dm[k] * v;
            }
        }
        if excess == 0.0 {
            continue;
        }
        raised[i] = excess;
        // Taken back only where another class is the majority, to give it
        // to.
        let pos: f64 = (0..n)
            .filter(|&k| major(x, k) != i)
            .map(|k| dm[k] * x[k * nc + i])
            .sum();
        let f = (excess / pos).min(1.0);
        for k in 0..n {
            let m = major(x, k);
            if m != i {
                let take = f * x[k * nc + i];
                x[k * nc + i] -= take;
                x[k * nc + m] += take;
            }
        }
    }
    raised
}

/// The factors of `I - w L` by block Thomas elimination: the diagonal
/// blocks' LU after elimination and the coupling blocks (column-major
/// `nc x nc`, as [`crate::dense`]).
struct BlockTridiagonal {
    nc: usize,
    lu: Vec<f64>,
    piv: Vec<usize>,
    /// Sub-diagonal blocks `A_k` (row `k`, column `k - 1`).
    sub: Vec<f64>,
    /// Super-diagonal blocks `C_k` (row `k`, column `k + 1`), already
    /// multiplied by the inverse of the eliminated diagonal block `k`.
    sup: Vec<f64>,
}

impl BlockTridiagonal {
    fn factor(lin: &Linear, w: f64) -> Result<Self, AdvanceError> {
        if lin.nc == 8 {
            return Self::factor_fixed::<8, 64>(lin, w);
        }
        let (n, nc) = (lin.dm.len(), lin.nc);
        let nn = nc * nc;
        // Row k of L: (q_k / -dm_k) X_{k-1}, (q_{k+1} - p_k) / dm_k X_k,
        // p_{k+1} / dm_k X_{k+1}; faces at the ends carry nothing.
        let blk = |src: &[f64], k: usize, i: usize, j: usize| {
            if k == 0 || k >= n {
                0.0
            } else {
                src[k * nn + i * nc + j]
            }
        };
        let mut lu = vec![0.0; n * nn];
        let mut piv = vec![0; n * nc];
        let mut sub = vec![0.0; n * nn];
        let mut sup = vec![0.0; n * nn];
        for k in 0..n {
            let d = lin.dm[k];
            // Column-major entries: [col * nc + row].
            let mut dk = vec![0.0; nn];
            for i in 0..nc {
                for j in 0..nc {
                    let l =
                        (blk(&lin.q, k + 1, i, j) - blk(&lin.p, k, i, j)) / d;
                    dk[j * nc + i] = f64::from(u8::from(i == j)) - w * l;
                    sub[k * nn + j * nc + i] = w * blk(&lin.q, k, i, j) / d;
                    sup[k * nn + j * nc + i] =
                        -w * blk(&lin.p, k + 1, i, j) / d;
                }
            }
            if k > 0 {
                // D_k -= A_k * (D_{k-1}^-1 C_{k-1}).
                for j in 0..nc {
                    for i in 0..nc {
                        let mut s = 0.0;
                        for l in 0..nc {
                            s += sub[k * nn + l * nc + i]
                                * sup[(k - 1) * nn + j * nc + l];
                        }
                        dk[j * nc + i] -= s;
                    }
                }
            }
            let pk = &mut piv[k * nc..(k + 1) * nc];
            lu_factor(&mut dk, nc, pk).map_err(|()| {
                AdvanceError(format!("singular diffusion block at cell {k}"))
            })?;
            // C_k <- D_k^-1 C_k, column by column.
            for j in 0..nc {
                let col = &mut sup[k * nn + j * nc..k * nn + (j + 1) * nc];
                lu_solve(&dk, nc, pk, col);
            }
            lu[k * nn..(k + 1) * nn].copy_from_slice(&dk);
        }
        Ok(Self {
            nc,
            lu,
            piv,
            sub,
            sup,
        })
    }

    /// [`Self::factor`] for `NC` classes (`NN = NC * NC`): the same
    /// operations in the same order, with loop bounds the compiler knows.
    fn factor_fixed<const NC: usize, const NN: usize>(
        lin: &Linear,
        w: f64,
    ) -> Result<Self, AdvanceError> {
        let n = lin.dm.len();
        let zero = [0.0_f64; NN];
        let blk = |src: &[f64], k: usize| -> [f64; NN] {
            if k == 0 || k >= n {
                zero
            } else {
                src[k * NN..(k + 1) * NN].try_into().expect("NN entries")
            }
        };
        let mut lu = vec![0.0; n * NN];
        let mut piv = vec![0; n * NC];
        let mut sub = vec![0.0; n * NN];
        let mut sup = vec![0.0; n * NN];
        for k in 0..n {
            let d = lin.dm[k];
            let (qk1, pk, qk, pk1) = (
                blk(&lin.q, k + 1),
                blk(&lin.p, k),
                blk(&lin.q, k),
                blk(&lin.p, k + 1),
            );
            let mut dk = [0.0_f64; NN];
            let mut sk = [0.0_f64; NN];
            let mut ck = [0.0_f64; NN];
            for i in 0..NC {
                for j in 0..NC {
                    let l = (qk1[i * NC + j] - pk[i * NC + j]) / d;
                    dk[j * NC + i] = f64::from(u8::from(i == j)) - w * l;
                    sk[j * NC + i] = w * qk[i * NC + j] / d;
                    ck[j * NC + i] = -w * pk1[i * NC + j] / d;
                }
            }
            if k > 0 {
                let prev = &sup[(k - 1) * NN..k * NN];
                for j in 0..NC {
                    let mut s = [0.0_f64; NC];
                    for l in 0..NC {
                        let c = prev[j * NC + l];
                        for i in 0..NC {
                            s[i] += sk[l * NC + i] * c;
                        }
                    }
                    for i in 0..NC {
                        dk[j * NC + i] -= s[i];
                    }
                }
            }
            let mut pv = [0_usize; NC];
            lu_factor_n::<NC, NN>(&mut dk, &mut pv).map_err(|()| {
                AdvanceError(format!("singular diffusion block at cell {k}"))
            })?;
            for j in 0..NC {
                let col: &mut [f64; NC] = (&mut ck[j * NC..(j + 1) * NC])
                    .try_into()
                    .expect("NC entries");
                lu_solve_n::<NC, NN>(&dk, &pv, col);
            }
            lu[k * NN..(k + 1) * NN].copy_from_slice(&dk);
            piv[k * NC..(k + 1) * NC].copy_from_slice(&pv);
            sub[k * NN..(k + 1) * NN].copy_from_slice(&sk);
            sup[k * NN..(k + 1) * NN].copy_from_slice(&ck);
        }
        Ok(Self {
            nc: NC,
            lu,
            piv,
            sub,
            sup,
        })
    }

    /// Solves `(I - w L) u = b` in place (`b` row-major `(n, nc)`).
    fn solve(&self, b: &mut [f64]) {
        if self.nc == 8 {
            self.solve_fixed::<8, 64>(b);
            return;
        }
        let nc = self.nc;
        let nn = nc * nc;
        let n = b.len() / nc;
        for k in 0..n {
            if k > 0 {
                for i in 0..nc {
                    let mut s = 0.0;
                    for l in 0..nc {
                        s +=
                            self.sub[k * nn + l * nc + i] * b[(k - 1) * nc + l];
                    }
                    b[k * nc + i] -= s;
                }
            }
            lu_solve(
                &self.lu[k * nn..(k + 1) * nn],
                nc,
                &self.piv[k * nc..(k + 1) * nc],
                &mut b[k * nc..(k + 1) * nc],
            );
        }
        for k in (0..n.saturating_sub(1)).rev() {
            for i in 0..nc {
                let mut s = 0.0;
                for l in 0..nc {
                    s += self.sup[k * nn + l * nc + i] * b[(k + 1) * nc + l];
                }
                b[k * nc + i] -= s;
            }
        }
    }

    /// [`Self::solve`] for `NC` classes (`NN = NC * NC`): the same
    /// operations in the same order, with loop bounds the compiler knows.
    fn solve_fixed<const NC: usize, const NN: usize>(&self, b: &mut [f64]) {
        let n = b.len() / NC;
        for k in 0..n {
            let (done, rest) = b.split_at_mut(k * NC);
            let cur: &mut [f64; NC] =
                (&mut rest[..NC]).try_into().expect("NC entries");
            if k > 0 {
                let prev = &done[(k - 1) * NC..];
                let sub = &self.sub[k * NN..(k + 1) * NN];
                let mut s = [0.0_f64; NC];
                for l in 0..NC {
                    let bl = prev[l];
                    for i in 0..NC {
                        s[i] += sub[l * NC + i] * bl;
                    }
                }
                for i in 0..NC {
                    cur[i] -= s[i];
                }
            }
            let lu: &[f64; NN] = self.lu[k * NN..(k + 1) * NN]
                .try_into()
                .expect("NN entries");
            let piv: &[usize; NC] = self.piv[k * NC..(k + 1) * NC]
                .try_into()
                .expect("NC pivots");
            lu_solve_n::<NC, NN>(lu, piv, cur);
        }
        for k in (0..n.saturating_sub(1)).rev() {
            let (head, tail) = b.split_at_mut((k + 1) * NC);
            let next = &tail[..NC];
            let cur = &mut head[k * NC..];
            let sup = &self.sup[k * NN..(k + 1) * NN];
            let mut s = [0.0_f64; NC];
            for l in 0..NC {
                let bl = next[l];
                for i in 0..NC {
                    s[i] += sup[l * NC + i] * bl;
                }
            }
            for i in 0..NC {
                cur[i] -= s[i];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        advance, advance_keeping, assemble, step, Arc, Column,
        FaceCoefficients, FaceControls, Linear, StepControls, StepError,
    };
    use crate::element_diffusion::Paquette;
    use spyres_next_num::Exact;

    /// A column of `n` cells and three classes with diffusive fluxes
    /// coupled between the classes, the third the majority (its rows make
    /// the fluxes sum to zero), and a start composition with steps in it.
    fn column(n: usize) -> (Linear, Vec<f64>) {
        let nc = 3;
        #[allow(clippy::cast_precision_loss)]
        let dm: Vec<f64> = (0..n).map(|k| 1.0 + 0.1 * k as f64).collect();
        let mut p = vec![0.0; n * nc * nc];
        let mut q = vec![0.0; n * nc * nc];
        for k in 1..n {
            #[allow(clippy::cast_precision_loss)]
            let c = 0.3 + 0.05 * (k % 3) as f64;
            let b = k * nc * nc;
            for (i, j, v) in [
                (0, 0, c),
                (0, 1, 0.1 * c),
                (1, 1, 0.7 * c),
                (1, 0, 0.05 * c),
            ] {
                p[b + i * nc + j] = v;
                q[b + i * nc + j] = -v;
            }
            for j in 0..nc {
                let s = p[b + j] + p[b + nc + j];
                p[b + 2 * nc + j] = -s;
                q[b + 2 * nc + j] = s;
            }
        }
        let x = (0..n)
            .flat_map(|k| {
                let a = if k < n / 2 { 0.2 } else { 0.01 };
                let b = if k % 4 == 0 { 0.05 } else { 0.1 };
                [a, b, 1.0 - a - b]
            })
            .collect();
        (Linear::from_blocks(nc, dm, p, q), x)
    }

    /// Guards the frozen run's kept midpoint in `step`: the composition
    /// kept after half of an even number of substeps is, bit for bit,
    /// the separate advance over half the sub-call in half the substeps
    /// (the controller's predicted midpoint before the two were merged).
    #[test]
    fn the_kept_midpoint_is_the_separate_half_advance_bit_for_bit() {
        let (lin, x0) = column(40);
        for (dt, sub) in [(3.0, 8), (0.7, 16), (25.0, 2)] {
            let mut full = x0.clone();
            let (_, kept) =
                advance_keeping(&lin, &mut full, dt, sub, Some(sub / 2))
                    .expect("advance");
            let mut half = x0.clone();
            advance(&lin, &mut half, 0.5 * dt, sub / 2).expect("advance");
            let kept: Vec<u64> =
                kept.expect("kept").iter().map(|v| v.to_bits()).collect();
            let half: Vec<u64> = half.iter().map(|v| v.to_bits()).collect();
            assert_eq!(kept, half, "dt {dt}, {sub} substeps");
            let mut plain = x0.clone();
            advance(&lin, &mut plain, dt, sub).expect("advance");
            assert_eq!(
                full.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                plain.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "keeping changes the full advance"
            );
        }
    }

    #[test]
    fn artificial_diffusion_ramps_and_upwind_switches_above_v_limit() {
        let nc = 2;
        let msun = crate::consts::M_SUN;
        let make_col = |ad_boost: f64, upwind: f64, xm1: f64| Column {
            a: vec![1.0, 4.0, 5.485_799e-4],
            dm: vec![1.0e20, 1.0e20],
            dm_bar: vec![0.0, 1.0e20],
            alfa: vec![0.0, 0.3],
            t: vec![1.0e5, 1.0e5],
            rho: vec![1.0e-5, 1.0e-5],
            eta: vec![-5.0, -5.0],
            gam: vec![0.1, 0.1],
            r_face: vec![1.0e10, 1.0e10],
            r_mid: vec![1.0e10, 1.0e10],
            dlnp_dm: vec![0.0, 0.0],
            dlnt_dm: vec![0.0, 0.0],
            dlnrho_dm: vec![0.0, 0.0],
            grav: vec![1.0e5, 1.0e5],
            limit_coeff: vec![1.0, 1.0],
            xm: vec![0.0, xm1],
            charge: vec![1.0, 2.0, 1.0, 2.0],
            star_dt: 1.0e5,
            ad_dm_full_on: 1.0e-13,
            ad_dm_full_off: 2.0e-13,
            ad_boost_factor: ad_boost,
            upwind_abs_v_limit: upwind,
            rad_accel: Vec::new(),
        };
        let x = [0.7, 0.3, 0.6, 0.4];
        let fc = FaceCoefficients::from_parts(
            nc,
            vec![0.0, 0.0, 1.0e-3, -1.0e-3],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0],
        );
        // Centered advection + no AD.
        let lin_base =
            assemble(&make_col(0.0, 1.0e99, 1.5e-13 * msun), &fc, &x);
        // Upwind switches full weight onto inner (gt>0) and outer (gt<0) cells.
        let lin_up = assemble(&make_col(0.0, 5.0e-4, 1.5e-13 * msun), &fc, &x);
        let (pb, qb) = lin_base.blocks();
        let (pu, qu) = lin_up.blocks();
        let b = nc * nc;
        // Row 0 is major class (mass conservation), check row 1 (class 1, gt < 0).
        let idx = b + nc + 1;
        assert!(
            (qu[idx] - qb[idx]).abs() > 0.0 && (pu[idx] - pb[idx]).abs() > 0.0,
            "upwind must shift advection weight between p and q"
        );
        // Mid-ramp AD (xm = 1.5e-13 Msun -> factor = 0.5 * boost).
        let lin_ad = assemble(&make_col(20.0, 1.0e99, 1.5e-13 * msun), &fc, &x);
        let lin_ad_off =
            assemble(&make_col(20.0, 1.0e99, 2.5e-13 * msun), &fc, &x);
        assert_eq!(lin_ad_off.blocks(), lin_base.blocks());
        let (pa, qa) = lin_ad.blocks();
        assert!((pa[idx] - pb[idx]).abs() > 0.0);
        assert!((qa[idx] - qb[idx]).abs() > 0.0);
        // Mass conservation holds on every face: column sums are zero.
        for j in 0..nc {
            assert!(
                (pa[b + j] + pa[b + nc + j]).abs()
                    <= 1.0e-12 * pa[idx].abs().max(1.0)
            );
        }
    }

    #[test]
    fn max_sub_calls_counts_accepted_only_and_guards_rejected() {
        let nc = 2;
        let col = Arc::new(Column {
            a: vec![1.0, 4.0, 5.485_799e-4],
            dm: vec![1.0e20, 1.0e20],
            dm_bar: vec![0.0, 1.0e20],
            alfa: vec![0.0, 0.5],
            t: vec![1.0e5, 1.0e5],
            rho: vec![1.0e-5, 1.0e-5],
            eta: vec![-5.0, -5.0],
            gam: vec![0.1, 0.1],
            r_face: vec![1.0e10, 1.0e10],
            r_mid: vec![1.0e10, 0.99e10],
            dlnp_dm: vec![0.0, -1.0e-18],
            dlnt_dm: vec![0.0, -2.5e-19],
            dlnrho_dm: vec![0.0, -7.5e-19],
            grav: vec![1.0e5, 1.0e5],
            limit_coeff: vec![1.0, 1.0],
            xm: vec![0.0, 1.0e20],
            charge: vec![1.0, 2.0, 1.0, 2.0],
            star_dt: 1.0e6,
            ad_dm_full_on: -1.0,
            ad_dm_full_off: -1.0,
            ad_boost_factor: 0.0,
            upwind_abs_v_limit: 1.0e99,
            rad_accel: Vec::new(),
        });
        let ctl = Arc::new(FaceControls::mesa_default(nc));
        let x0 = [0.7, 0.3, 0.6, 0.4];
        // Tight tolerance on a huge step forces multiple rejected sub-calls
        // before any accept. With `max_sub_calls = 1`, the old combined check
        // (`sub_calls + rejected >= max_sub_calls`) failed immediately on the
        // first reject; accepted-only counting reaches either a clean accept
        // or the dedicated `StepError::Rejected` guard.
        let mut x = x0;
        let sc = StepControls {
            tol: 1.0e-10,
            max_sub_calls: 1,
            first: 1.0,
            ..StepControls::default_controls()
        };
        let res = step::<Exact, Paquette<Exact>>(
            &col,
            &mut x,
            1.0e14,
            &ctl,
            &Paquette::<Exact>::new(),
            &sc,
        );
        match res {
            Ok(st) => {
                assert_eq!(st.sub_calls, 1);
                assert!(
                    st.rejected >= 1,
                    "expected >= 1 rejected sub-call before accept"
                );
            }
            Err(StepError::SubCalls(1)) => {}
            Err(StepError::Rejected(guard)) => assert_eq!(guard, 64),
            Err(other) => panic!("unexpected error: {other:?}"),
        }
        // Carrying a smaller `first` avoids initial rejects relative to 1.0.
        let mut x_full = x0;
        let sc_tight = StepControls {
            tol: 1.0e-8,
            max_sub_calls: 400,
            first: 1.0,
            ..StepControls::default_controls()
        };
        let st_full = step::<Exact, Paquette<Exact>>(
            &col,
            &mut x_full,
            1.0e12,
            &ctl,
            &Paquette::<Exact>::new(),
            &sc_tight,
        )
        .expect("full-start step");
        let mut x_carried = x0;
        let sc_carried = StepControls {
            first: st_full.next,
            ..sc_tight
        };
        let st_carried = step::<Exact, Paquette<Exact>>(
            &col,
            &mut x_carried,
            1.0e12,
            &ctl,
            &Paquette::<Exact>::new(),
            &sc_carried,
        )
        .expect("carried-start step");
        assert!(
            st_carried.rejected <= st_full.rejected,
            "carried first ({:.3e}) rejected {} > full-start {}",
            sc_carried.first,
            st_carried.rejected,
            st_full.rejected
        );
    }
}
