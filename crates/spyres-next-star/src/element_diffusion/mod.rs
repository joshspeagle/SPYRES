// SPDX-License-Identifier: GPL-3.0-or-later
//! Element diffusion at one face: the classes of the network's species and
//! the diffusion velocities of MESA's Burgers solve (`#2225`, the
//! `1.5M_with_diffusion` canary).
//!
//! MESA moves the network's species in classes, each with one velocity
//! (`diffusion_class_representative`, `diffusion_class_A_max`,
//! `star/private/diffusion.f90:1968-1999`). At every face it solves
//! Burgers' equations for the `nc` classes and the electrons (`m = nc + 1`
//! particles, the electrons last) and turns the solution into an advective
//! velocity per class (gravitational settling, thermal diffusion and the
//! electron-density gradient) plus a concentration-diffusion matrix
//! `sigma_lnC` (`star/private/diffusion_support.f90:244-779`).
//!
//! This module is that per-face kernel as a pure function of the face's
//! inputs, so that a separate diffusion operator or the coupled composition
//! solve can call it:
//!
//! - [`class_map`]: the class of each species;
//! - [`CellComposition`]: a cell's class concentrations and the electron
//!   slot (`get_matrix_coeffs`, `diffusion_support.f90:82-110`);
//! - [`face_composition`]: the face's concentrations and their radial
//!   gradients (`get1_CXZn_face`, `diffusion_support.f90:207-241`);
//! - [`face_velocities`]: resistance coefficients (Stanton & Murillo 2016
//!   for ion pairs, a [`PairCoefficients`] source for the pairs with the
//!   electrons, [`Paquette`] in the engine), the CGS Burgers solve with or
//!   without the heat-flow equations, in units that keep trace classes
//!   accurate (`burgers.rs`), and the velocities with MESA's limits.
//!
//! Only MESA's default path is implemented: the CGS solver
//! (`diffusion_use_cgs_solver = .true.`), Stanton & Murillo ion
//! coefficients (`diffusion_use_paquette = .false.`), blended into Caplan,
//! Bauer & Freeman's from the plasma coupling `Gamma = 3` and replaced by
//! them above 10 (`diffusion_use_caplan`, `coeffs.rs`), no radiative
//! levitation. The lab intake reads the diffusion controls and
//! refuses the other paths by name (`do_element_diffusion` and the
//! controls that act with it).
//!
//! The rest of the operator: [`operator`] (the column's linear flux
//! operator, TR-BDF2 advances and the controlled step), [`star_step`]
//! (MESA's region, surface merge, typical charges and the call on a star
//! state) and [`transport`] (the transport stage of the recipe, in MESA's
//! order: the mixing formed from the start state, the diffusion with its
//! face coefficients, then the mixing with the same faces).
//!
//! Layouts: per-particle vectors have length `m` with the electrons at
//! index `nc`; pair matrices are row-major `(m, m)`, entry `(i, j)` at
//! `i * m + j`; `sigma_lnc` is `(nc, nc)` in MESA's index order (see
//! [`FaceVelocities::sigma_lnc`]). Units are CGS.

use spyres_next_num::MathPolicy;

use crate::consts::{AMU, BOLTZM};

mod burgers;
mod charge;
mod coeffs;
pub mod operator;
mod paquette;
mod paquette_tables;
pub mod star_step;
pub mod transport;

use burgers::Gradients;
use coeffs::resistances;
pub use paquette::Paquette;

/// Smallest class mass fraction the solve uses (`diffusion_support.f90:91`).
pub const TINY_X: f64 = 1.0e-50;

/// The class of each species: the first class `j < nc - 1` whose
/// `class_a_max[j]` is at least the species' mass number `A = Z + N`, else
/// the last class; with the full net, species `i` is class `i`
/// (`diffusion.f90:1968-1999`). Entries of `class_a_max` past its length
/// count as 0, as MESA's unset slots do.
///
/// # Panics
///
/// If `nc` is 0 without the full net.
#[must_use]
pub fn class_map(
    species_a: &[f64],
    class_a_max: &[f64],
    nc: usize,
    full_net: bool,
) -> Vec<usize> {
    if full_net {
        return (0..species_a.len()).collect();
    }
    assert!(nc > 0, "diffusion needs at least one class");
    species_a
        .iter()
        .map(|&a| {
            (0..nc - 1)
                .find(|&j| a <= class_a_max.get(j).copied().unwrap_or(0.0))
                .unwrap_or(nc - 1)
        })
        .collect()
}

/// A cell's composition in the form the Burgers solve uses, for `m = nc +
/// 1` particles with the electrons last (`get_matrix_coeffs`,
/// `diffusion_support.f90:82-110`).
#[derive(Debug, Clone, PartialEq)]
pub struct CellComposition {
    /// Mass fractions of the classes, floored at [`TINY_X`], and in slot
    /// `nc` the electrons' `A_e / sum_j A_j C_j`.
    pub x: Vec<f64>,
    /// Charges: the classes' typical charges and `-1` for the electrons.
    pub z: Vec<f64>,
    /// Concentrations per electron, `C_j = X_j / (A_j sum_i Z_i X_i /
    /// A_i)`; 1 for the electrons.
    pub c: Vec<f64>,
}

impl CellComposition {
    /// From the classes' mass fractions `x` and typical charges `z`
    /// (length `nc`) and the particle masses `a` (amu, length `nc + 1`,
    /// the electrons last).
    ///
    /// # Panics
    ///
    /// If the lengths do not agree.
    #[must_use]
    pub fn new(x: &[f64], z: &[f64], a: &[f64]) -> Self {
        let nc = x.len();
        assert!(z.len() == nc && a.len() == nc + 1, "lengths");
        let mut xs: Vec<f64> = x.iter().map(|v| v.max(TINY_X)).collect();
        let mut zs = z.to_vec();
        let mut tmp = 0.0;
        for j in 0..nc {
            tmp += zs[j] * xs[j] / a[j];
        }
        let mut c: Vec<f64> =
            (0..nc).map(|j| xs[j] * (1.0 / (a[j] * tmp))).collect();
        c.push(1.0);
        let mut ac = 0.0;
        for j in 0..nc {
            ac += a[j] * c[j];
        }
        xs.push(a[nc] / ac);
        zs.push(-1.0);
        Self { x: xs, z: zs, c }
    }
}

/// The composition at a face between an outer and an inner cell
/// (`get1_CXZn_face`, `diffusion_support.f90:207-241`).
#[derive(Debug, Clone, PartialEq)]
pub struct FaceComposition {
    /// Mass fractions (length `m`).
    pub x: Vec<f64>,
    /// Charges (length `m`).
    pub z: Vec<f64>,
    /// Concentrations (length `m`).
    pub c: Vec<f64>,
    /// `C_j / X_j` (length `m`).
    pub c_div_x: Vec<f64>,
    /// `dC_j / dr` (cm^-1, length `m`), outward.
    pub dc_dr: Vec<f64>,
    /// `d ln n_e / dr` (cm^-1).
    pub dlnne_dr: f64,
}

/// Interpolates `x` and `z` to the face with weight `alfa` on the inner
/// cell (`alfa = dm_outer / (dm_outer + dm_inner)`), and differences the
/// cells' concentrations with `d_dr_factor = 4 pi r^2 rho_face / dm_bar`
/// (cm^-1). `dln_rho_dr` is the face's `d ln rho / dr` (cm^-1).
#[must_use]
pub fn face_composition(
    outer: &CellComposition,
    inner: &CellComposition,
    a: &[f64],
    alfa: f64,
    d_dr_factor: f64,
    dln_rho_dr: f64,
) -> FaceComposition {
    let m = a.len();
    let nc = m - 1;
    let beta = 1.0 - alfa;
    let x: Vec<f64> = (0..m)
        .map(|j| alfa * inner.x[j] + beta * outer.x[j])
        .collect();
    let z: Vec<f64> = (0..m)
        .map(|j| alfa * inner.z[j] + beta * outer.z[j])
        .collect();
    let mut tmp = 0.0;
    for j in 0..nc {
        tmp += z[j] * x[j] / a[j];
    }
    let c_div_x: Vec<f64> = (0..m).map(|j| 1.0 / (a[j] * tmp)).collect();
    let c: Vec<f64> = (0..m).map(|j| x[j] * c_div_x[j]).collect();
    let dc_dr: Vec<f64> = (0..m)
        .map(|j| (outer.c[j] - inner.c[j]) * d_dr_factor)
        .collect();
    let (mut tmp_in, mut tmp_out) = (0.0, 0.0);
    for j in 0..nc {
        tmp_in += inner.z[j] * inner.x[j] / a[j];
        tmp_out += outer.z[j] * outer.x[j] / a[j];
    }
    let dlnne_dr = dln_rho_dr + ((tmp_out - tmp_in) / tmp) * d_dr_factor;
    FaceComposition {
        x,
        z,
        c,
        c_div_x,
        dc_dr,
        dlnne_dr,
    }
}

/// Resistance coefficients of the particle pairs that the Stanton & Murillo
/// fit does not replace: in MESA, Paquette et al. (1986) for all pairs,
/// after which only the ion-ion block is overwritten
/// (`diffusion_support.f90:365-479`). The engine's are [`Paquette`],
/// which fills only the pairs with the electrons, and the ion pairs only
/// where they are needed (above plasma coupling 10, MESA keeps Paquette's
/// `Zdiff` terms of the ion pairs, `diffusion_support.f90:421-424`).
pub trait PairCoefficients {
    /// Fills `kdiff` (g cm^-3 s^-1), `zdiff`, `zdiff1`, `zdiff2`
    /// (row-major `(m, m)`) for temperature `t` (K), particle masses `a`
    /// (amu), charges `charge` and number densities `nd` (cm^-3, electrons
    /// last).
    #[allow(clippy::too_many_arguments)]
    fn fill(
        &self,
        rho: f64,
        t: f64,
        a: &[f64],
        charge: &[f64],
        nd: &[f64],
        kdiff: &mut [f64],
        zdiff: &mut [f64],
        zdiff1: &mut [f64],
        zdiff2: &mut [f64],
    );

    /// Fills the four coefficients of the ion pairs (the `(m - 1, m - 1)`
    /// block) as [`Self::fill`]; an implementation whose `fill` already
    /// fills every pair may leave this empty.
    #[allow(clippy::too_many_arguments)]
    fn fill_ion_pairs(
        &self,
        rho: f64,
        t: f64,
        a: &[f64],
        charge: &[f64],
        nd: &[f64],
        kdiff: &mut [f64],
        zdiff: &mut [f64],
        zdiff1: &mut [f64],
        zdiff2: &mut [f64],
    );
}

/// The face's structure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceState {
    /// Temperature (K).
    pub t: f64,
    /// Density (g cm^-3).
    pub rho: f64,
    /// Electron degeneracy parameter of the inner cell (MESA's `eta(k)`).
    pub eta: f64,
    /// Gravity `G m / r^2` (cm s^-2), positive.
    pub grav: f64,
    /// `d ln T / dr` (cm^-1).
    pub dln_t_dr: f64,
    /// MESA's temperature and coupling blend at the face, in `[0, 1]`
    /// (`get_limit_coeffs`); 0 turns diffusion off there.
    pub limit_coeff: f64,
    /// Mass exterior to the face from the top of the diffusion region (g).
    pub xm: f64,
    /// Distance between the outer and inner cell centres (cm).
    pub dr: f64,
    /// The star's time step (s), for the surface velocity limit.
    pub dt: f64,
    /// Plasma coupling of the inner cell (MESA's `gam(k)`), which picks
    /// the ion coefficients ([`FaceControls::use_caplan`]).
    pub gam: f64,
}

/// Controls of the face kernel, at MESA's defaults by [`Default`].
#[derive(Debug, Clone, PartialEq)]
pub struct FaceControls {
    /// `cgs_thermal_diffusion_eta_full_on` (0): full heat-flow terms below.
    pub eta_full_on: f64,
    /// `cgs_thermal_diffusion_eta_full_off` (2): none above.
    pub eta_full_off: f64,
    /// `diffusion_v_max` (1e-3, cm s^-1): cap on the largest velocity.
    pub v_max: f64,
    /// `diffusion_Vlimit` (0: off): cap in cell crossings per step.
    pub vlimit: f64,
    /// `diffusion_Vlimit_dm_full_on` (Msun, -1).
    pub vlimit_dm_full_on: f64,
    /// `diffusion_Vlimit_dm_full_off` (Msun, -1).
    pub vlimit_dm_full_off: f64,
    /// `diffusion_class_factor` per class (1).
    pub class_factor: Vec<f64>,
    /// `diffusion_use_caplan` (true): ion coefficients of Caplan, Bauer &
    /// Freeman (2022) at plasma coupling above 10, blended with Stanton &
    /// Murillo's between 3 and 10; Stanton & Murillo's everywhere when
    /// false.
    pub use_caplan: bool,
}

impl FaceControls {
    /// MESA's defaults (`star/defaults/controls.defaults`) for `nc` classes.
    #[must_use]
    pub fn mesa_default(nc: usize) -> Self {
        Self {
            eta_full_on: 0.0,
            eta_full_off: 2.0,
            v_max: 1.0e-3,
            vlimit: 0.0,
            vlimit_dm_full_on: -1.0,
            vlimit_dm_full_off: -1.0,
            class_factor: vec![1.0; nc],
            use_caplan: true,
        }
    }
}

/// Velocities at one face (cm s^-1, outward positive).
#[derive(Debug, Clone, PartialEq)]
pub struct FaceVelocities {
    /// Advective velocity per class (MESA's `v_advection`): the gravity,
    /// thermal and electron-density terms, corrected so that the mass flux
    /// sums to zero and capped.
    pub v_advection: Vec<f64>,
    /// Its gravity part (`vlnP`).
    pub v_lnp: Vec<f64>,
    /// Its thermal part (`vlnT`).
    pub v_lnt: Vec<f64>,
    /// Its radiative part (`v_rad`; 0 without levitation).
    pub v_rad: Vec<f64>,
    /// Concentration-diffusion coefficients (cm^2 s^-1) in MESA's
    /// layout: entry `i * nc + j` multiplies `d ln C_j / dr` in the
    /// velocity of class `i`.
    pub sigma_lnc: Vec<f64>,
    /// Total velocity per class, `v_advection_i - sum_j sigma_ij dC_j/dr /
    /// C_j`.
    pub v_total: Vec<f64>,
    /// Coefficients of the electric field: `e_ap`, `e_at`, `e_ar`.
    pub e_apr: [f64; 3],
    /// Its composition coefficients `e_ax` (length `m`).
    pub e_ax: Vec<f64>,
}

/// Why a face could not be solved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaceError(pub String);

impl core::fmt::Display for FaceError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.0)
    }
}

use burgers::solve_with_rad;

/// The diffusion velocities at one face (`get1_coeffs_face` and the face
/// part of `get_matrix_coeffs`, `diffusion_support.f90:120-175, 244-311`),
/// for particle masses `a` (amu, electrons last).
///
/// # Errors
///
/// When a Burgers system is singular.
pub fn face_velocities<M: MathPolicy>(
    a: &[f64],
    comp: &FaceComposition,
    s: &FaceState,
    ctl: &FaceControls,
    pairs: &dyn PairCoefficients,
) -> Result<FaceVelocities, FaceError> {
    face_velocities_with_rad::<M>(a, comp, s, ctl, pairs, None)
}

/// As [`face_velocities`], with optional per-class radiative accelerations
/// `rad_accel` (`cm s^-2`, length `a.len() - 1`).
///
/// # Errors
///
/// When a Burgers system is singular.
pub fn face_velocities_with_rad<M: MathPolicy>(
    a: &[f64],
    comp: &FaceComposition,
    s: &FaceState,
    ctl: &FaceControls,
    pairs: &dyn PairCoefficients,
    rad_accel: Option<&[f64]>,
) -> Result<FaceVelocities, FaceError> {
    let nc = a.len() - 1;
    if s.limit_coeff <= 0.0 {
        // No diffusion across the face: nothing is solved, and the field
        // coefficients (diagnostics only) are zero.
        return Ok(FaceVelocities {
            v_advection: vec![0.0; nc],
            v_lnp: vec![0.0; nc],
            v_lnt: vec![0.0; nc],
            v_rad: vec![0.0; nc],
            sigma_lnc: vec![0.0; nc * nc],
            v_total: vec![0.0; nc],
            e_apr: [0.0; 3],
            e_ax: vec![0.0; nc + 1],
        });
    }
    let (charge, nd, kd) = resistances::<M>(a, comp, s, pairs, ctl.use_caplan);
    let rad = rad_accel.filter(|r| r.iter().any(|&v| v != 0.0));
    let g = if s.eta < ctl.eta_full_on {
        solve_with_rad(a, &charge, &nd, &kd, true, rad)?
    } else if s.eta > ctl.eta_full_off {
        solve_with_rad(a, &charge, &nd, &kd, false, rad)?
    } else {
        let w =
            (s.eta - ctl.eta_full_on) / (ctl.eta_full_off - ctl.eta_full_on);
        let g1 = solve_with_rad(a, &charge, &nd, &kd, false, rad)?;
        let g2 = solve_with_rad(a, &charge, &nd, &kd, true, rad)?;
        g1.blend(&g2, w)
    };
    let mut v = velocities(a, comp, s, ctl, &g);
    for i in 0..nc {
        let mut vt = v.v_advection[i];
        for j in 0..nc {
            vt -= v.sigma_lnc[i * nc + j] * comp.dc_dr[j] / comp.c[j];
        }
        v.v_total[i] = vt;
    }
    Ok(v)
}

/// The velocities from the Burgers coefficients, with the mass-flux
/// correction on the most abundant class and the caps
/// (`get1_diffusion_velocities`, CGS branch, `diffusion_support.f90:621-747`).
fn velocities(
    a: &[f64],
    comp: &FaceComposition,
    s: &FaceState,
    ctl: &FaceControls,
    g: &Gradients,
) -> FaceVelocities {
    let m = a.len();
    let nc = m - 1;
    let mut out = FaceVelocities {
        v_advection: vec![0.0; nc],
        v_lnp: vec![0.0; nc],
        v_lnt: vec![0.0; nc],
        v_rad: vec![0.0; nc],
        sigma_lnc: vec![0.0; nc * nc],
        v_total: vec![0.0; nc],
        e_apr: g.e_apr,
        e_ax: g.e_ax.clone(),
    };
    if s.limit_coeff <= 0.0 {
        return out;
    }
    let msun = crate::consts::M_SUN;
    let (on, off) =
        (ctl.vlimit_dm_full_on * msun, ctl.vlimit_dm_full_off * msun);
    let vcross = s.dr / s.dt;
    let (vmax_limit, alfa) = if s.xm >= off || ctl.vlimit <= 0.0 {
        (1.0e99, 0.0)
    } else if s.xm <= on {
        (vcross * ctl.vlimit, 1.0)
    } else {
        let w = (s.xm - off) / (on - off);
        (vcross * ctl.vlimit / w, w)
    };
    let lc = s.limit_coeff;
    let kt = BOLTZM * s.t;
    for i in 0..nc {
        let f = ctl.class_factor[i];
        for j in 0..nc {
            out.sigma_lnc[j * nc + i] = -lc * f * kt * g.ax[j * m + i];
        }
        out.v_lnp[i] = g.ap[i] * AMU * s.grav * f * lc;
        out.v_lnt[i] = g.at[i] * kt * s.dln_t_dr * f * lc;
        out.v_rad[i] = g.ar[i] * f * lc;
        out.v_advection[i] = out.v_lnp[i] + out.v_lnt[i] + out.v_rad[i];
    }
    for i in 0..nc {
        let mut sum = 0.0;
        for j in 0..nc {
            sum += out.sigma_lnc[i * nc + j];
        }
        out.v_advection[i] -= comp.dlnne_dr * sum;
        if comp.x[i] < 1.0e-15 {
            out.v_advection[i] = 0.0;
        }
    }
    // Zero mass flux: the most abundant class (first maximum) takes the rest.
    let mut im = 0;
    for i in 1..nc {
        if comp.x[i] > comp.x[im] {
            im = i;
        }
    }
    let mut flux = 0.0;
    for i in 0..nc {
        flux += comp.x[i] * out.v_advection[i];
    }
    out.v_advection[im] += -flux / comp.x[im];
    let mut vmax = out.v_advection.iter().fold(0.0_f64, |v, x| v.max(x.abs()));
    let scale = |out: &mut FaceVelocities, frac: f64| {
        for i in 0..nc {
            out.v_advection[i] *= frac;
            for j in 0..nc {
                out.sigma_lnc[j * nc + i] *= frac;
            }
        }
    };
    if vmax > ctl.v_max {
        scale(&mut out, ctl.v_max / vmax);
        vmax = ctl.v_max;
    }
    if alfa > 0.0 && vmax > vmax_limit {
        scale(&mut out, vmax_limit / vmax);
    }
    out
}
