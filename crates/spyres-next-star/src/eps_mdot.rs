// SPDX-License-Identifier: GPL-3.0-or-later
//! Mass-change energy heating (`eps_mdot`) and overlap bookkeeping kernels
//! matching MESA `26.4.1` (`star/private/eps_mdot.f90`,
//! `star/private/mass_utils.f90`) and frozen `spyres-star::mesh::eps_mdot`
//! (`#2205`, G12 Step 2a).
//!
//! All cell-mass bookkeeping and energy balances use double-double arithmetic
//! ([`Dd`], ~106-bit significand) and Neumaier compensated sums
//! ([`AccurateSum`]) from [`spyres_next_num::dd`], preserving full `f64`
//! precision even when `|dm_new - dm_old| / dm ~ 1e-10` deep inside a star.
//!
//! Arrays inside the overlap routines follow upstream's 1-based indexing
//! (`0` unused where noted, `0` meaning "outside the star", `-1` meaning
//! "unset") so every line remains directly checkable against MESA Fortran.

use spyres_next_num::dd::{AccurateSum, Dd};
use spyres_next_num::MathPolicy;

use crate::error::ToyError as StarError;

/// Returns a 1-based array of `n` zeros (length `n + 1`).
#[inline]
#[must_use]
fn zero_slot(n: usize) -> Vec<Dd> {
    vec![Dd::ZERO; n + 1]
}

/// Converts an `f64` to [`Dd`].
#[inline]
fn d(x: f64) -> Dd {
    Dd::from_f64(x)
}

/// Downward inter-cell mass flux `F[0..=nz]` (`g`, zero-based, with
/// `F[nz] = 0` at the center and `F[0] = sum(change_in_dm)` at the surface)
/// from `change_in_dm[k] = dm_new[k] - dm_old[k]` (`find_mass_flux`,
/// `star/private/eps_mdot.f90:64-80`).
#[must_use]
pub fn find_mass_flux(change_in_dm: &[Dd]) -> Vec<Dd> {
    let nz = change_in_dm.len();
    let mut flux = vec![Dd::ZERO; nz + 1];
    for k in (0..nz).rev() {
        flux[k] = flux[k + 1] + change_in_dm[k];
    }
    flux
}

/// Overlaps between two meshes produced by [`make_compressed_intersect`].
#[derive(Clone, Debug)]
pub struct CompressedIntersect {
    /// `mesh_intersects(1:2*nz)`: overlap masses (`g`), element `0` unused.
    pub mesh_intersects: Vec<Dd>,
    /// `ranges(1:2*nz, 1:2)` as `[j, k]` pairs, element `0` unused.
    /// `j` indexes `dm1`, `k` indexes `dm2`; `0` means outside the star and
    /// `-1` marks an unset slot.
    pub ranges: Vec<[i32; 2]>,
}

/// Overlap masses between `dm1[1..=nz]` and `dm2[1..=nz]`
/// (`make_compressed_intersect`, `star/private/mass_utils.f90:195-349`).
///
/// # Panics
/// Panics if `nz == 0` or either slice is shorter than `nz + 1`.
#[must_use]
pub fn make_compressed_intersect(
    dm1: &[Dd],
    dm2: &[Dd],
    nz: usize,
) -> CompressedIntersect {
    assert!(nz >= 1 && dm1.len() > nz && dm2.len() > nz);
    let mut mesh_intersects = zero_slot(2 * nz);
    let mut ranges = vec![[-1_i32, -1_i32]; 2 * nz + 1];
    let mut remainders1 = dm1[..=nz].to_vec();
    let mut remainders2 = dm2[..=nz].to_vec();

    let (mut j, mut k) = (nz, nz);
    let mut counter = 2 * nz;
    let idx = |v: usize| i32::try_from(v).expect("zone index fits in i32");

    let mut side;
    let mut diff;
    if dm1[j] > dm2[j] {
        side = 1;
        ranges[counter] = [idx(j), idx(k)];
        mesh_intersects[counter] = dm2[k];
        counter -= 1;
        remainders1[j] -= dm2[k];
        remainders2[k] -= dm2[k];
        diff = AccurateSum::from_dd(dm1[j] - dm2[k]);
    } else {
        side = 2;
        ranges[counter] = [idx(j), idx(k)];
        mesh_intersects[counter] = dm1[j];
        counter -= 1;
        remainders1[j] -= dm1[j];
        remainders2[k] -= dm1[j];
        diff = AccurateSum::from_dd(dm2[k] - dm1[j]);
    }

    while k > 0 && j > 0 && ((side == 1 && k > 1) || (side == 2 && j > 1)) {
        if side == 1 {
            k -= 1;
            ranges[counter] = [idx(j), idx(k)];
            if dm2[k] < diff.value() {
                mesh_intersects[counter] = dm2[k];
                counter -= 1;
                remainders1[j] -= dm2[k];
                remainders2[k] -= dm2[k];
                diff -= dm2[k];
            } else {
                mesh_intersects[counter] = diff.value();
                counter -= 1;
                remainders1[j] = diff.rsub(remainders1[j]).value();
                remainders2[k] = diff.rsub(remainders2[k]).value();
                diff = diff.rsub(dm2[k]);
                side = 2;
            }
        } else {
            j -= 1;
            ranges[counter] = [idx(j), idx(k)];
            if dm1[j] < diff.value() {
                mesh_intersects[counter] = dm1[j];
                counter -= 1;
                remainders1[j] -= dm1[j];
                remainders2[k] -= dm1[j];
                diff -= dm1[j];
            } else {
                mesh_intersects[counter] = diff.value();
                counter -= 1;
                remainders1[j] = diff.rsub(remainders1[j]).value();
                remainders2[k] = diff.rsub(remainders2[k]).value();
                diff = diff.rsub(dm1[j]);
                side = 1;
            }
        }
    }

    if j > 1 {
        for i in (1..=j).rev() {
            ranges[counter] = [idx(i), 0];
            mesh_intersects[counter] = remainders1[i];
            counter -= 1;
        }
    } else {
        for i in (1..=k).rev() {
            ranges[counter] = [0, idx(i)];
            mesh_intersects[counter] = remainders2[i];
            counter -= 1;
        }
    }
    CompressedIntersect {
        mesh_intersects,
        ranges,
    }
}

/// For each destination `j` in `0..=nz`, returns `(i_min[j], i_max[j])`
/// paired with it in `ranges[1..=2*nz]` (`find_i_ranges`,
/// `star/private/mass_utils.f90:353-377`).
///
/// # Panics
/// Panics if any `j` entry in `ranges[1..=2*nz]` is negative.
#[must_use]
pub fn find_i_ranges(nz: usize, ranges: &[[i32; 2]]) -> (Vec<i32>, Vec<i32>) {
    let unset = i32::try_from(nz + 1).expect("nz fits in i32");
    let mut i_min = vec![unset; nz + 1];
    let mut i_max = vec![-1_i32; nz + 1];
    for &[j, i] in &ranges[1..=2 * nz] {
        let j = usize::try_from(j).expect("ranges(:,1) is set and >= 0");
        if i < i_min[j] {
            i_min[j] = i;
        }
        if i > i_max[j] {
            i_max[j] = i;
        }
    }
    (i_min, i_max)
}

/// Non-rectangular row `arr(lo..)` for one destination cell `j`.
#[derive(Clone, Debug, Default)]
pub struct PassFractionRow {
    /// Lower bound `i_min[j]`.
    pub lo: i32,
    /// Values `pf(j)%arr(i_min[j]:i_max[j])`.
    pub arr: Vec<Dd>,
}

impl PassFractionRow {
    #[inline]
    fn at(&self, i: i32) -> Dd {
        self.arr[usize::try_from(i - self.lo).expect("index in row")]
    }

    #[inline]
    fn at_mut(&mut self, i: i32) -> &mut Dd {
        &mut self.arr[usize::try_from(i - self.lo).expect("index in row")]
    }
}

/// Precomputed pass-fraction table from [`prepare_pass_fraction`].
#[derive(Clone, Debug)]
pub struct PassFraction {
    /// `i_min(0:nz)`.
    pub i_min: Vec<i32>,
    /// `i_max(0:nz)`.
    pub i_max: Vec<i32>,
    /// `pf(0:nz)`.
    pub pf: Vec<PassFractionRow>,
}

/// Builds the pass-fraction table (`prepare_pass_fraction`,
/// `star/private/mass_utils.f90:389-443`): fraction of the mass ending in
/// cell `j` (or, for `j = 0`, of `delta_m`) passing through cell `i`.
///
/// # Panics
/// Panics if `nz` does not fit in `i32` or if `ranges` contains an invalid
/// index.
#[must_use]
pub fn prepare_pass_fraction(
    nz: usize,
    delta_m: Dd,
    dm: &[Dd],
    mesh_intersects: &[Dd],
    ranges: &[[i32; 2]],
) -> PassFraction {
    let (i_min, i_max) = find_i_ranges(nz, ranges);
    let mut pf: Vec<PassFractionRow> = (0..=nz)
        .map(|j| {
            let len = usize::try_from(i_max[j] - i_min[j] + 1).unwrap_or(0);
            PassFractionRow {
                lo: i_min[j],
                arr: vec![Dd::ZERO; len],
            }
        })
        .collect();

    let mut counter = 1;
    for j in 0..=nz {
        for i in i_min[j]..=i_max[j] {
            *pf[j].at_mut(i) = mesh_intersects[counter];
            counter += 1;
        }
    }

    for j in 0..=nz {
        let jj = i32::try_from(j).expect("nz fits in i32");
        for i in (i_min[j] + 1)..=jj.min(i_max[j]) {
            let below = pf[j].at(i - 1);
            *pf[j].at_mut(i) = pf[j].at(i) + below;
        }
        for i in (jj.max(i_min[j])..i_max[j]).rev() {
            let above = pf[j].at(i + 1);
            *pf[j].at_mut(i) = pf[j].at(i) + above;
        }
    }

    for j in 0..=nz {
        for l in i_min[j]..=i_max[j] {
            let value = pf[j].at(l);
            *pf[j].at_mut(l) = if j > 0 {
                value / dm[j.max(1)]
            } else {
                -value / delta_m
            };
        }
    }
    PassFraction { i_min, i_max, pf }
}

/// Evaluates the fraction of mass ending in `j` passing through `i`
/// (`compute_pass_fraction`, `star/private/mass_utils.f90:448-462`).
///
/// # Panics
/// Panics if `j` does not fit in `i32` or `i` is outside the row bounds of
/// `p.pf[j]`.
#[must_use]
pub fn compute_pass_fraction(i: i32, j: usize, p: &PassFraction) -> Dd {
    let jj = i32::try_from(j).expect("nz fits in i32");
    if i >= p.i_min[j] && i <= p.i_max[j] {
        p.pf[j].at(i)
    } else if i > jj.max(p.i_max[j]) || i < jj.min(p.i_min[j]) {
        Dd::ZERO
    } else {
        Dd::ONE
    }
}

/// For each cell `i` in `1..=nz`, returns the range `(j_min[i], j_max[i])` of
/// destination cells whose mass passes through it (`find_j_ranges`,
/// `star/private/mass_utils.f90:467-542`). Element `0` is unused.
///
/// # Panics
/// Panics if `nz + 1` does not fit in `i32`.
#[must_use]
pub fn find_j_ranges(
    nz: usize,
    ranges: &[[i32; 2]],
    mass_flux: &[Dd],
) -> (Vec<i32>, Vec<i32>) {
    let zero = Dd::ZERO;
    let unset = i32::try_from(nz + 1).expect("nz fits in i32");
    let mut j_min = vec![unset; nz + 1];
    let mut j_max = vec![-1_i32; nz + 1];
    for i in 1..=nz {
        let ii = i32::try_from(i).expect("nz fits in i32");
        if mass_flux[i] >= zero && mass_flux[i + 1] >= zero {
            j_min[i] = ii;
        }
        if mass_flux[i] <= zero && mass_flux[i + 1] <= zero {
            j_max[i] = ii;
        }
        if mass_flux[i] >= zero && mass_flux[i + 1] <= zero {
            j_min[i] = ii;
            j_max[i] = ii;
        }
    }
    for &[j, i] in &ranges[1..=2 * nz] {
        if i > 0 {
            let i = usize::try_from(i).expect("positive index");
            if mass_flux[i] >= zero && mass_flux[i + 1] >= zero && j > j_max[i]
            {
                j_max[i] = j;
            }
            if mass_flux[i] <= zero && mass_flux[i + 1] <= zero && j < j_min[i]
            {
                j_min[i] = j;
            }
            if mass_flux[i] <= zero && mass_flux[i + 1] >= zero {
                if j < j_min[i] {
                    j_min[i] = j;
                }
                if j > j_max[i] {
                    j_max[i] = j;
                }
            }
        }
    }
    (j_min, j_max)
}

/// Three-region mass-adjustment snapshot recorded before `adjust_mass`
/// (`star/private/adjust_mass.f90:75-95, 808-829`).
#[derive(Clone, Debug)]
pub struct AdjustMassRegions {
    /// Cell masses before mass adjustment (`g`, length `nz`, surface first).
    pub dm_before: Vec<f64>,
    /// Cell total energies before mass adjustment (`erg`, length `nz`).
    pub total_energy_profile_before: Vec<f64>,
    /// Fractional change `adjust_mass_outer_frac_sub1` for `j < k_below_const_q`.
    pub outer_frac_sub1: f64,
    /// Fractional change `adjust_mass_mid_frac_sub1` for
    /// `k_below_const_q <= j < k_const_mass`.
    pub mid_frac_sub1: f64,
    /// Fractional change `adjust_mass_inner_frac_sub1` for `j >= k_const_mass`.
    pub inner_frac_sub1: f64,
    /// Upstream 1-based `k_below_const_q`.
    pub k_below_const_q: usize,
    /// Upstream 1-based `k_const_mass`.
    pub k_const_mass: usize,
}

/// Inputs to [`eval_eps_mdot`] (CGS, surface first, length `nz`).
#[derive(Clone, Copy, Debug)]
pub struct EpsMdotInputs<'a> {
    /// Post-adjustment cell masses (`g`).
    pub dm_after: &'a [f64],
    /// Gas + radiation pressure (`erg cm^-3`).
    pub peos: &'a [f64],
    /// Density (`g cm^-3`).
    pub rho: &'a [f64],
    /// Temperature (`K`).
    pub t: &'a [f64],
    /// Specific heat at constant pressure (`erg g^-1 K^-1`).
    pub cp: &'a [f64],
    /// Adiabatic temperature gradient (`dimensionless`).
    pub grada: &'a [f64],
    /// Actual temperature gradient (`dimensionless`).
    pub gradt: &'a [f64],
    /// Luminosity at outer face of each cell (`erg s^-1`).
    pub lum: &'a [f64],
    /// Post-adjustment cell total energies (`erg`).
    pub total_energy_profile_after: &'a [f64],
    /// Pre-adjustment snapshot and region boundaries.
    pub regions: &'a AdjustMassRegions,
    /// Mass-change rate (`g s^-1`; negative for mass loss, positive for
    /// accretion).
    pub mstar_dot: f64,
    /// Timestep duration (`s`).
    pub dt: f64,
    /// Multiplicative scale on output `eps_mdot` (`eps_mdot_factor`).
    pub eps_mdot_factor: f64,
    /// Scale on leakage fraction (`eps_mdot_leak_frac_factor`, default `1.0`).
    pub eps_mdot_leak_frac_factor: f64,
}

/// Output of [`eval_eps_mdot`].
#[derive(Clone, Debug, PartialEq)]
pub struct EpsMdotOutput {
    /// Per-cell mass-change heating rate (`erg g^-1 s^-1`, length `nz`).
    pub eps_mdot: Vec<f64>,
    /// Surface acoustic work rate (`erg s^-1`, `eps_mdot.f90:613`).
    pub mdot_acoustic_surface: f64,
    /// Surface adiabatic energy rate (`erg s^-1`, `eps_mdot.f90:654`).
    pub mdot_adiabatic_surface: f64,
}

/// `interpolate_onto_faces` (`star/private/eps_mdot.f90:48-62`).
/// `vec` is 0-based, `dm` is 1-based [`Dd`], `j` is 1-based face in `1..=nz+1`.
#[inline]
fn interpolate_onto_faces(vec: &[f64], dm: &[Dd], nz: usize, j: usize) -> f64 {
    if j == 1 {
        vec[0]
    } else if j == nz + 1 {
        vec[nz - 1]
    } else {
        let dmbar1 = ((dm[j - 1] + dm[j]) / 2.0).to_f64();
        let beta = (dm[j - 1] / (2.0 * dmbar1)).to_f64();
        let alpha = 1.0 - beta;
        alpha * vec[j - 2] + beta * vec[j - 1]
    }
}

/// `set_leak_frac` (`star/private/eps_mdot.f90:142-187`). Returns 1-based
/// `leak_frac(1..=nz)` with element `0` unused.
fn set_leak_frac(
    lum: &[f64],
    dt: f64,
    thermal_energy: &[f64],
    grad_r_sub_grad_a: &[f64],
    mass_flux: &[Dd],
    factor: f64,
) -> Vec<f64> {
    let nz = lum.len();
    let mut leak_frac = vec![0.0_f64; nz + 1];
    for k in 1..=nz {
        let mass_flux_bar = if k == 1 {
            mass_flux[1].to_f64()
        } else {
            ((mass_flux[k - 1] + mass_flux[k]) / 2.0).to_f64()
        };
        if grad_r_sub_grad_a[k].abs() == 0.0 || mass_flux_bar == 0.0 {
            leak_frac[k] = 1.0;
        } else {
            let val = factor
                * (lum[k - 1] * dt
                    / (grad_r_sub_grad_a[k]
                        * thermal_energy[k]
                        * mass_flux_bar))
                    .abs();
            leak_frac[k] = val.min(1.0);
        }
    }
    leak_frac
}

struct LeakState<'a> {
    nz: usize,
    pf: &'a PassFraction,
    j_min: &'a [i32],
    j_max: &'a [i32],
    dm: &'a [Dd],
    delta_m: Dd,
    eps_mdot_per_total_mass: &'a [f64],
    leak_frac: &'a [f64],
    accumulated: Vec<f64>,
    mdot_adiabatic_surface: f64,
}

impl LeakState<'_> {
    /// `leak` (`star/private/eps_mdot.f90:399-470`).
    #[allow(clippy::float_cmp)]
    fn leak(&mut self, i_start: usize, i_end: usize) {
        if i_start == i_end {
            return;
        }
        let forward = i_start < i_end;
        let step = |i: usize| if forward { i + 1 } else { i - 1 };
        let prev = |i: usize| if forward { i - 1 } else { i + 1 };
        let end_excl = step(i_end);
        let mut excess = vec![0.0_f64; self.nz + 1];
        let mut i = i_start;
        while i != end_excl {
            if self.leak_frac[i] == 1.0 {
                if i != i_start && self.leak_frac[prev(i)] < 1.0 {
                    for j in self.j_min[i]..=self.j_max[i] {
                        let ju = usize::try_from(j).expect("j >= 0");
                        self.accumulated[i] += excess[ju];
                        excess[ju] = 0.0;
                    }
                }
            } else {
                for j in self.j_min[i]..=self.j_max[i] {
                    let ju = usize::try_from(j).expect("j >= 0");
                    if (i == i_end && ju > 0) || ju == i {
                        self.accumulated[i] += excess[ju];
                        excess[ju] = 0.0;
                    } else if i == i_end && i == 1 && ju == 0 {
                        let pass_frac = compute_pass_fraction(1, 0, self.pf);
                        excess[ju] = (d(excess[ju])
                            - self.delta_m
                                * pass_frac
                                * d(self.eps_mdot_per_total_mass[1]))
                        .to_f64();
                        self.mdot_adiabatic_surface +=
                            (1.0 - self.leak_frac[i_end]) * excess[ju];
                        self.accumulated[i] +=
                            self.leak_frac[i_end] * excess[ju];
                        excess[ju] = 0.0;
                    } else {
                        let ii = i32::try_from(i).expect("nz fits in i32");
                        let pass_frac = compute_pass_fraction(ii, ju, self.pf);
                        let pass_mass = if ju > 0 {
                            pass_frac * self.dm[ju]
                        } else {
                            -pass_frac * self.delta_m
                        };
                        let next = d(excess[ju])
                            + self.dm[i]
                                * d(self.eps_mdot_per_total_mass[i])
                                * pass_mass;
                        self.accumulated[i] = (d(self.accumulated[i])
                            + d(self.leak_frac[i]) * next)
                            .to_f64();
                        excess[ju] =
                            (d(1.0 - self.leak_frac[i]) * next).to_f64();
                    }
                }
            }
            i = step(i);
        }
    }
}

/// `leak_control` (`star/private/eps_mdot.f90:189-397`). Returns 1-based
/// `accumulated(1..=nz)` and `mdot_adiabatic_surface`.
#[allow(clippy::too_many_arguments, clippy::float_cmp)]
fn leak_control(
    nz: usize,
    mass_flux: &[Dd],
    dm: &[Dd],
    mesh_intersects: &[Dd],
    ranges: &[[i32; 2]],
    total_mass_through_cell: &[Dd],
    eps_mdot_per_total_mass: &[f64],
    leak_frac: &[f64],
) -> (Vec<f64>, f64) {
    let zero = Dd::ZERO;
    let delta_m = if mass_flux[1] == zero {
        d(-1.0)
    } else {
        mass_flux[1]
    };
    let pf = prepare_pass_fraction(nz, delta_m, dm, mesh_intersects, ranges);
    let (j_min, j_max) = find_j_ranges(nz, ranges, mass_flux);

    let mut st = LeakState {
        nz,
        pf: &pf,
        j_min: &j_min,
        j_max: &j_max,
        dm,
        delta_m,
        eps_mdot_per_total_mass,
        leak_frac,
        accumulated: vec![0.0_f64; nz + 1],
        mdot_adiabatic_surface: 0.0,
    };

    let (mut i_start, mut i_end) = (1_usize, 1_usize);
    let mut sgn: i32 = if mass_flux[1] == zero {
        0
    } else if mass_flux[1] > zero {
        1
    } else {
        -1
    };
    while i_start <= nz && i_end <= nz {
        if sgn > 0 {
            if mass_flux[i_end + 1] > zero {
                i_end += 1;
            } else if mass_flux[i_end + 1] < zero {
                st.leak(i_start, i_end);
                i_start = i_end;
                sgn = -1;
            } else {
                st.leak(i_start, i_end);
                i_start = i_end;
                sgn = 0;
            }
        } else if sgn < 0 {
            if mass_flux[i_start + 1] < zero {
                i_start += 1;
            } else if mass_flux[i_start + 1] > zero {
                st.leak(i_start, i_end);
                i_end = i_start;
                sgn = 1;
            } else {
                st.leak(i_start, i_end);
                i_end = i_start;
                sgn = 0;
            }
        } else if mass_flux[i_start + 1] > zero {
            i_start += 1;
            i_end += 1;
            sgn = 1;
        } else if mass_flux[i_start + 1] < zero {
            i_start += 1;
            i_end += 1;
            sgn = -1;
        } else {
            st.leak(i_start, i_end);
            i_start += 1;
            i_end += 1;
        }
    }

    let mdot_adiabatic_surface = st.mdot_adiabatic_surface;
    let mut accumulated = st.accumulated;
    for j in 1..=nz {
        accumulated[j] = (d(accumulated[j]) / dm[j]).to_f64();
    }
    for j in 1..=nz {
        if leak_frac[j] == 1.0 {
            accumulated[j] = (d(accumulated[j])
                + total_mass_through_cell[j] * d(eps_mdot_per_total_mass[j]))
            .to_f64();
        } else {
            let jj = i32::try_from(j).expect("nz fits in i32");
            accumulated[j] = (d(accumulated[j])
                + d(eps_mdot_per_total_mass[j])
                    * dm[j]
                    * compute_pass_fraction(jj, j, &pf))
            .to_f64();
        }
    }
    (accumulated, mdot_adiabatic_surface)
}

#[allow(clippy::too_many_arguments)]
fn compute_eps_mdot_per_total_mass(
    nz: usize,
    dm_after: &[f64],
    change_in_dm: &[Dd],
    mass_flux: &[Dd],
    total_mass_through_cell: &[Dd],
    te: &[f64],
    te_bar: &[f64],
    p_bar: &[f64],
    rho_bar: &[f64],
    density_weighted_flux: &[f64],
    after: &[f64],
    dt: f64,
) -> Vec<f64> {
    let mut eps_mdot_per_total_mass = vec![0.0_f64; nz + 1];
    for j in 1..=nz {
        let s_dm = dm_after[j - 1];
        let mut sum = AccurateSum::ZERO;
        sum += change_in_dm[j] * d(te_bar[j]);
        sum += mass_flux[j + 1] * d(te_bar[j] - te_bar[j + 1]);
        sum -= change_in_dm[j] * d(te[j - 1]);
        sum += d(p_bar[j])
            * (mass_flux[j] / d(rho_bar[j]) - d(density_weighted_flux[j]));
        sum -= d(p_bar[j + 1])
            * (mass_flux[j + 1] / d(rho_bar[j + 1])
                - d(density_weighted_flux[j + 1]));
        sum -= d(after[j - 1] - s_dm * te[j - 1]);
        eps_mdot_per_total_mass[j] =
            (sum.value() / d(s_dm * dt) / total_mass_through_cell[j]).to_f64();
    }
    eps_mdot_per_total_mass
}

fn prepare_mass_change(
    nz: usize,
    dm_after: &[f64],
    regions: &AdjustMassRegions,
) -> (Vec<Dd>, Vec<Dd>, Vec<Dd>) {
    let mut dm = zero_slot(nz);
    let mut prev_mesh_dm = zero_slot(nz);
    let mut change_in_dm = zero_slot(nz);
    for j in 1..=nz {
        dm[j] = d(dm_after[j - 1]);
        let before = d(regions.dm_before[j - 1]);
        let frac_sub1 = if j < regions.k_below_const_q {
            regions.outer_frac_sub1
        } else if j < regions.k_const_mass {
            regions.mid_frac_sub1
        } else {
            regions.inner_frac_sub1
        };
        change_in_dm[j] = before * d(frac_sub1);
        prev_mesh_dm[j] = dm[j] - change_in_dm[j];
    }
    (dm, prev_mesh_dm, change_in_dm)
}

struct FaceContext {
    total_mass_through_cell: Vec<Dd>,
    density_weighted_flux: Vec<f64>,
    te: Vec<f64>,
    p_bar: Vec<f64>,
    rho_bar: Vec<f64>,
    te_bar: Vec<f64>,
    grad_r_sub_grad_a: Vec<f64>,
    thermal_energy: Vec<f64>,
}

fn build_face_context(
    nz: usize,
    inputs: &EpsMdotInputs<'_>,
    prev_mesh_dm: &[Dd],
    change_in_dm: &[Dd],
    mass_flux: &[Dd],
) -> FaceContext {
    let mut density_weighted_flux = vec![0.0_f64; nz + 2];
    for j in (1..=nz).rev() {
        density_weighted_flux[j] = (d(density_weighted_flux[j + 1])
            + change_in_dm[j] / d(inputs.rho[j - 1]))
        .to_f64();
    }
    let zero = Dd::ZERO;
    let mut total_mass_through_cell = zero_slot(nz);
    for j in 1..=nz {
        let inflow = if mass_flux[j] > zero {
            mass_flux[j]
        } else {
            zero
        };
        let outflow = if mass_flux[j + 1] < zero {
            mass_flux[j + 1]
        } else {
            zero
        };
        total_mass_through_cell[j] = prev_mesh_dm[j] + inflow - outflow;
    }

    let te: Vec<f64> = (1..=nz)
        .map(|j| {
            (d(inputs.regions.total_energy_profile_before[j - 1])
                / prev_mesh_dm[j])
                .to_f64()
        })
        .collect();
    let mut p_bar = vec![0.0_f64; nz + 2];
    let mut rho_bar = vec![0.0_f64; nz + 2];
    let mut te_bar = vec![0.0_f64; nz + 2];
    for j in 1..=nz + 1 {
        p_bar[j] = interpolate_onto_faces(inputs.peos, prev_mesh_dm, nz, j);
        rho_bar[j] = interpolate_onto_faces(inputs.rho, prev_mesh_dm, nz, j);
        te_bar[j] = interpolate_onto_faces(&te, prev_mesh_dm, nz, j);
    }
    let mut grad_r_sub_grad_a = vec![0.0_f64; nz + 1];
    for j in 1..nz {
        let grad_t_mid = 0.5 * (inputs.gradt[j - 1] + inputs.gradt[j]);
        grad_r_sub_grad_a[j] = inputs.grada[j - 1] - grad_t_mid;
    }
    grad_r_sub_grad_a[nz] = grad_r_sub_grad_a[nz - 1];
    let mut thermal_energy = vec![0.0_f64; nz + 1];
    for j in 1..=nz {
        thermal_energy[j] = inputs.t[j - 1] * inputs.cp[j - 1];
    }

    FaceContext {
        total_mass_through_cell,
        density_weighted_flux,
        te,
        p_bar,
        rho_bar,
        te_bar,
        grad_r_sub_grad_a,
        thermal_energy,
    }
}

/// Per-cell total energy profile (`erg`, length `nz`, surface first) matching
/// [`crate::physics::grav_energy`] and MESA's `eval_deltaM_total_energy_integrals`
/// / `eval_total_energy_profile` (`star/private/star_utils.f90:2439-2560`) for
/// non-rotating stars without turbulent energy:
/// `dm[k] * (e[k] + 0.5 * (-G * m_k / r_k - G * m_{k+1} / r_{k+1}) + ke[k])`.
///
/// Face masses include the inner boundary's `M_center` and the inner face
/// of zone `nz - 1` reads `-G M_center / R_center`, 0 at a true centre
/// (`star_utils.f90:2247-2262`, `#2225` G18). When `vel` is
/// supplied (`v_flag` face velocities in `cm s^-1`), `ke[k]` is
/// `0.25 * (v[k]^2 + v[k+1]^2)` (`0.25 * v[nz-1]^2` at the center).
///
/// # Errors
/// Returns [`StarError::Model`] if slice lengths disagree with `dm.len()`.
pub fn total_energy_profile(
    dm: &[f64],
    ln_r: &[f64],
    e: &[f64],
    vel: Option<&[f64]>,
    (m_center, r_center): (f64, f64),
) -> Result<Vec<f64>, StarError> {
    total_energy_profile_cgrav(dm, ln_r, e, vel, ((m_center, r_center), &[]))
}

/// [`total_energy_profile`] with MESA's per-face `cgrav` in the potential
/// energy using the force-consistent midpoint integral
/// ([`crate::physics::cell_force_pe_cgrav`]) when `cgrav` is non-empty,
/// eliminating the spurious `-<m/r> * dcgrav` term from `eps_mdot` when
/// `cgrav(r, P, rho)` varies across faces. Empty `cgrav` takes the bare-`G`
/// path bit-for-bit.
///
/// # Errors
///
/// As [`total_energy_profile`], and a `cgrav` of another length than the
/// cells.
pub fn total_energy_profile_cgrav(
    dm: &[f64],
    ln_r: &[f64],
    e: &[f64],
    vel: Option<&[f64]>,
    ((m_center, r_center), cgrav): ((f64, f64), &[f64]),
) -> Result<Vec<f64>, StarError> {
    let nz = dm.len();
    if !cgrav.is_empty() && cgrav.len() != nz {
        return Err(StarError::Model(format!(
            "total_energy_profile: {} cgrav values for nz={nz}",
            cgrav.len()
        )));
    }
    if ln_r.len() != nz || e.len() != nz {
        return Err(StarError::Model(format!(
            "total_energy_profile: inconsistent lengths for nz={nz}"
        )));
    }
    if let Some(v) = vel {
        if v.len() != nz {
            return Err(StarError::Model(format!(
                "total_energy_profile: vel length {} != nz={nz}",
                v.len()
            )));
        }
    }
    #[allow(clippy::float_cmp)]
    let all_std_g =
        cgrav.is_empty() || cgrav.iter().all(|&g| g == crate::consts::G);
    let pe_all = (!all_std_g).then(|| {
        crate::physics::cell_force_pe_cgrav(
            dm,
            ln_r,
            (m_center, r_center),
            cgrav,
            true,
        )
    });
    let m_face = crate::physics::face_masses(dm);
    let g = |k: usize| {
        if all_std_g {
            crate::consts::G
        } else {
            crate::cgrav::at(cgrav, k)
        }
    };
    let mut profile = Vec::with_capacity(nz);
    for k in 0..nz {
        let pe = if let Some(p) = &pe_all {
            p[k]
        } else {
            let r0 = spyres_next_num::Exact::exp(ln_r[k]);
            let grav0 = -(g(k) * (m_face[k] + m_center) / r0);
            let grav1 = if k + 1 < nz {
                let r1 = spyres_next_num::Exact::exp(ln_r[k + 1]);
                -(g(k + 1) * (m_face[k + 1] + m_center) / r1)
            } else if r_center > 0.0 {
                -(g(nz - 1) * m_center / r_center)
            } else {
                0.0
            };
            0.5 * (grav0 + grav1)
        };
        let ke = vel.map_or(0.0, |v| {
            let v0 = v[k];
            let v1 = if k + 1 < nz { v[k + 1] } else { 0.0 };
            0.25 * (v0 * v0 + v1 * v1)
        });
        profile.push(dm[k] * (e[k] + ke + pe));
    }
    Ok(profile)
}

/// Computes per-cell mass-change heating `eps_mdot` (`erg g^-1 s^-1`) and
/// surface acoustic/adiabatic energy rates matching MESA's `calculate_eps_mdot`
/// (`star/private/eps_mdot.f90:472-704`).
///
/// # Errors
/// Returns [`StarError::Model`] if `mstar_dot != 0.0` and `dt` is non-positive
/// or non-finite, if `nz < 2`, or if any input slice length disagrees with
/// `inputs.dm_after.len()`.
pub fn eval_eps_mdot(
    inputs: &EpsMdotInputs<'_>,
) -> Result<EpsMdotOutput, StarError> {
    let nz = inputs.dm_after.len();
    #[allow(clippy::float_cmp)]
    if inputs.mstar_dot == 0.0 {
        return Ok(EpsMdotOutput {
            eps_mdot: vec![0.0; nz],
            mdot_acoustic_surface: 0.0,
            mdot_adiabatic_surface: 0.0,
        });
    }
    if !(inputs.dt > 0.0 && inputs.dt.is_finite()) {
        return Err(StarError::Model(format!(
            "eval_eps_mdot: non-positive or non-finite dt={}",
            inputs.dt
        )));
    }
    let reg = inputs.regions;
    let len_ok = nz >= 2
        && reg.dm_before.len() == nz
        && reg.total_energy_profile_before.len() == nz
        && inputs.peos.len() == nz
        && inputs.rho.len() == nz
        && inputs.t.len() == nz
        && inputs.cp.len() == nz
        && inputs.grada.len() == nz
        && inputs.gradt.len() == nz
        && inputs.lum.len() == nz
        && inputs.total_energy_profile_after.len() == nz;
    if !len_ok {
        return Err(StarError::Model(format!(
            "eval_eps_mdot: inconsistent profile lengths for nz={nz}"
        )));
    }

    let delta_m = inputs.mstar_dot * inputs.dt;
    let (dm, prev_mesh_dm, change_in_dm) =
        prepare_mass_change(nz, inputs.dm_after, reg);
    let mut mass_flux = zero_slot(nz + 1);
    mass_flux[1..=nz + 1]
        .copy_from_slice(&find_mass_flux(&change_in_dm[1..=nz]));
    let CompressedIntersect {
        mesh_intersects,
        ranges,
    } = make_compressed_intersect(&dm, &prev_mesh_dm, nz);
    let fc = build_face_context(
        nz,
        inputs,
        &prev_mesh_dm,
        &change_in_dm,
        &mass_flux,
    );

    let mdot_acoustic_surface =
        ((delta_m * fc.p_bar[1]) / fc.rho_bar[1]) / inputs.dt;
    let eps_mdot_per_total_mass = compute_eps_mdot_per_total_mass(
        nz,
        inputs.dm_after,
        &change_in_dm,
        &mass_flux,
        &fc.total_mass_through_cell,
        &fc.te,
        &fc.te_bar,
        &fc.p_bar,
        &fc.rho_bar,
        &fc.density_weighted_flux,
        inputs.total_energy_profile_after,
        inputs.dt,
    );
    let leak_frac = set_leak_frac(
        inputs.lum,
        inputs.dt,
        &fc.thermal_energy,
        &fc.grad_r_sub_grad_a,
        &mass_flux,
        inputs.eps_mdot_leak_frac_factor,
    );
    let (accumulated, mdot_adiabatic_surface) = leak_control(
        nz,
        &mass_flux,
        &dm,
        &mesh_intersects,
        &ranges,
        &fc.total_mass_through_cell,
        &eps_mdot_per_total_mass,
        &leak_frac,
    );

    let eps_mdot: Vec<f64> = (1..=nz)
        .map(|j| inputs.eps_mdot_factor * accumulated[j])
        .collect();
    if let Some(path) = std::env::var_os("STAR_EPS_MDOT_DUMP") {
        use std::fmt::Write as _;
        let mut buf = format!(
            "# mstar_dot={:.16e}\tdt={:.16e}\tnz={nz}\n\
             k\tdm_after\tchange_in_dm\tmass_flux_k\tmass_flux_kp1\teps_mdot_k\n",
            inputs.mstar_dot, inputs.dt
        );
        for j in 1..=nz {
            let _ = writeln!(
                buf,
                "{}\t{:.16e}\t{:.16e}\t{:.16e}\t{:.16e}\t{:.16e}",
                j - 1,
                inputs.dm_after[j - 1],
                change_in_dm[j].to_f64(),
                mass_flux[j].to_f64(),
                mass_flux[j + 1].to_f64(),
                eps_mdot[j - 1],
            );
        }
        let _ = std::fs::write(path, buf);
    }
    Ok(EpsMdotOutput {
        eps_mdot,
        mdot_acoustic_surface,
        mdot_adiabatic_surface: -mdot_adiabatic_surface,
    })
}
