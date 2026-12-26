// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's second limit on the mixing coefficients, "limit sigma to avoid
//! negative mass fractions" (`get_convection_sigmas`,
//! `star/private/mix_info.f90:1447-1557` at `26.4.1`, `#2225`), and the
//! mixing regions it reads (`locate_mixing_boundaries`,
//! `mix_info.f90:799-966`).
//!
//! Above a central temperature `Tcenter_max_for_sig_min_factor_full_off`
//! (default `2.8e9` K) MESA scales the coefficients down near the
//! boundaries of each mixed region, to a floor `sig_min_factor_for_high_
//! Tcenter` (default `0.01`) reached at `Tcenter_min_for_sig_min_factor_
//! full_on` (`3.2e9` K). A face keeps more than the floor if that alone
//! would let a species of mass fraction above `1e-5` fall by more than a
//! tenth of its upper cell in one step (the "cushion"), and the floor
//! rises linearly to 1 over `max_delta_m_to_bdy_for_sig_min_factor` Msun
//! from the boundary. It runs only after the first limit
//! ([`crate::mixing::limit_sig`]) ran, that is when some coefficient is
//! at least 1 (`mix_info.f90:1434-1435`).
//!
//! Indices are MESA's minus one, cells and their outer faces surface
//! first. Upstream's slips are kept as they are:
//!
//! - The region's mass `s% m(ktop) - s% m(kbot)` (g) is compared with
//!   `delta_m_upper_for_sig_min_factor` and `delta_m_lower_for_sig_min_
//!   factor`, whose defaults (0.3 and 0.1) are in Msun
//!   (`mix_info.f90:1501-1504`): every region of more than 0.3 g takes the
//!   region factor 1.
//! - `dX = -dX` after `dX = x00 - xm1` (`mix_info.f90:1540-1544`): where
//!   the lower cell is richer, the cushion term is negative and never
//!   binds, so only a species falling inward limits the face.

use crate::consts::M_SUN;
use crate::mlt::MixClass;

/// The controls of the second limit, MESA's defaults
/// (`controls.defaults:11843-11908`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SigLimit {
    /// `sig_min_factor_for_high_Tcenter` (default `0.01`): the floor of
    /// the factor at and above `full_on`.
    pub factor: f64,
    /// `Tcenter_min_for_sig_min_factor_full_on` (K, default `3.2e9`).
    pub full_on: f64,
    /// `Tcenter_max_for_sig_min_factor_full_off` (K, default `2.8e9`):
    /// at or below it the limit is off.
    pub full_off: f64,
    /// `max_delta_m_to_bdy_for_sig_min_factor` (Msun, default `0.5`).
    pub max_delta_m_to_bdy: f64,
    /// `delta_m_upper_for_sig_min_factor` (default `0.3`, compared with a
    /// mass in g by upstream).
    pub delta_m_upper: f64,
    /// `delta_m_lower_for_sig_min_factor` (default `0.1`, compared with a
    /// mass in g by upstream).
    pub delta_m_lower: f64,
}

impl Default for SigLimit {
    fn default() -> Self {
        Self {
            factor: 0.01,
            full_on: 3.2e9,
            full_off: 2.8e9,
            max_delta_m_to_bdy: 0.5,
            delta_m_upper: 0.3,
            delta_m_lower: 0.1,
        }
    }
}

/// One boundary of a mixed region (`mix_bdy_loc`, `top_mix_bdy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MixBdy {
    /// The cell index `mix_bdy_loc` (MESA's minus one): a bottom boundary
    /// holds the region's lowest mixed face's cell below it (`k_bot =
    /// k + 1`), a top boundary the cell of its topmost mixed face.
    pub loc: usize,
    /// `top_mix_bdy`.
    pub top: bool,
}

/// MESA's mixing regions (`locate_mixing_boundaries`,
/// `mix_info.f90:799-848, 866-922`) from the faces' mixing types `class`
/// (surface first), centre to surface. MESA calls it after predictive
/// mixing and before overshooting and the `min_D_mix` floors
/// (`mix_info.f90:220-224`), so `class` is the table at that point. A
/// mixed centre has no bottom boundary; a mixed surface has its top at
/// cell 0. The burning flags it also sets are not read by the limit and
/// are not formed here.
#[must_use]
pub fn locate_mixing_boundaries(class: &[MixClass]) -> Vec<MixBdy> {
    let nz = class.len();
    let mut out = Vec::new();
    if nz < 2 {
        return out;
    }
    let mut in_region = class[nz - 1] != MixClass::None;
    // MESA's `do k = nz-1, 2, -1`.
    for k in (1..nz - 1).rev() {
        if in_region {
            if class[k] == MixClass::None {
                out.push(MixBdy { loc: k, top: true });
                in_region = false;
            }
        } else if class[k] != MixClass::None {
            out.push(MixBdy {
                loc: k + 1,
                top: false,
            });
            in_region = true;
        }
    }
    if in_region {
        out.push(MixBdy { loc: 0, top: true });
    }
    out
}

/// The cells of a state the limit reads.
#[derive(Clone, Copy)]
#[allow(missing_debug_implementations)]
pub struct SigCells<'a> {
    /// Central temperature `T(nz)` (K).
    pub t_center: f64,
    /// `q` of each face (fraction of `xmstar` inside it).
    pub q: &'a [f64],
    /// Mass inside each face, `s% m` (g).
    pub m: &'a [f64],
    /// Mass of the star above the inner boundary (g).
    pub xmstar: f64,
    /// Cell masses (g).
    pub dm: &'a [f64],
    /// Mass fraction of species `j` in cell `k`, as `x(j, k)`.
    pub x: &'a dyn Fn(usize, usize) -> f64,
    /// Number of species.
    pub n_species: usize,
}

/// Why the limit refused a region table (upstream's `mesa_error`).
fn bad(which: u8) -> String {
    format!(
        "get_convection_sigmas: bad mix bdy info {which} (mix_info.f90:1474-1488)"
    )
}

impl SigLimit {
    /// The factor at the central temperature `tc`: `None` where the limit
    /// is off (`tc <= full_off` or a factor of at least 1,
    /// `mix_info.f90:1451-1459`).
    #[must_use]
    pub fn factor_at(&self, tc: f64) -> Option<f64> {
        if tc <= self.full_off {
            return None;
        }
        let mut limit = self.factor;
        if tc < self.full_on {
            let alfa = (tc - self.full_off) / (self.full_on - self.full_off);
            limit = limit * alfa + (1.0 - alfa);
        }
        (limit < 1.0).then_some(limit)
    }

    /// Applies the limit to the face coefficients `sig` (g/s, faces
    /// surface first, at least `nz` long) after the first limit, over the
    /// regions `bdys` ([`locate_mixing_boundaries`]) of a step `dt` (s).
    /// Returns the number of faces changed.
    ///
    /// # Errors
    ///
    /// Where upstream stops on an inconsistent region table
    /// (`mix_info.f90:1474, 1482, 1488`); a boundary past the last one,
    /// which upstream would read out of bounds, is the same error.
    pub fn apply(
        &self,
        sig: &mut [f64],
        bdys: &[MixBdy],
        cells: &SigCells<'_>,
        dt: f64,
    ) -> Result<usize, String> {
        let Some(limit) = self.factor_at(cells.t_center) else {
            return Ok(0);
        };
        // MESA's `num_mix_regions == 0`: a region has a top boundary.
        if !bdys.iter().any(|b| b.top) {
            return Ok(0);
        }
        let nz = cells.dm.len();
        let (mut kbot, mut qbot, mut bdy) = if bdys[0].top {
            (nz - 1, 0.0, 0)
        } else {
            (bdys[0].loc, cells.q[bdys[0].loc], 1)
        };
        if bdy >= bdys.len() || !bdys[bdy].top {
            return Err(bad(1));
        }
        let mut ktop = bdys[bdy].loc;
        let mut changed = self.region(
            sig,
            cells,
            dt,
            limit,
            (ktop, kbot),
            (cells.q[ktop], qbot),
        );
        while bdy + 1 < bdys.len() {
            bdy += 1;
            if bdys[bdy].top {
                return Err(bad(2));
            }
            kbot = bdys[bdy].loc;
            qbot = cells.q[kbot];
            bdy += 1;
            if bdy >= bdys.len() || !bdys[bdy].top {
                return Err(bad(3));
            }
            ktop = bdys[bdy].loc;
            changed += self.region(
                sig,
                cells,
                dt,
                limit,
                (ktop, kbot),
                (cells.q[ktop], qbot),
            );
        }
        Ok(changed)
    }

    /// `do1_region` and `do1` (`mix_info.f90:1497-1554`) on the faces
    /// `max(1, ktop)..=kbot` of one region.
    fn region(
        &self,
        sig: &mut [f64],
        cells: &SigCells<'_>,
        dt: f64,
        limit: f64,
        (ktop, kbot): (usize, usize),
        (qtop, qbot): (f64, f64),
    ) -> usize {
        const CUSHION: f64 = 10.0;
        let delta_m = cells.m[ktop] - cells.m[kbot];
        let max_lim = if delta_m >= self.delta_m_upper {
            1.0
        } else if delta_m <= self.delta_m_lower {
            limit
        } else {
            let alfa = (delta_m - self.delta_m_lower)
                / (self.delta_m_upper - self.delta_m_lower);
            let beta = 1.0 - alfa;
            alfa + beta * limit
        };
        let mut changed = 0;
        for k in ktop.max(1)..=kbot {
            let mut siglim = sig[k];
            if siglim == 0.0 {
                continue;
            }
            // `min(q(k) - qbot, qtop - q(k))`, gfortran's `minsd` operand
            // order (the frozen engine's `f_min_mesa`).
            let (a, b) = (qtop - cells.q[k], cells.q[k] - qbot);
            let to_bdy = (if a < b { a } else { b }) * cells.xmstar / M_SUN;
            if to_bdy >= self.max_delta_m_to_bdy {
                continue;
            }
            let lim =
                limit + (max_lim - limit) * to_bdy / self.max_delta_m_to_bdy;
            if lim >= 1.0 {
                continue;
            }
            for j in 0..cells.n_species {
                let xm1 = (cells.x)(j, k - 1);
                let x00 = (cells.x)(j, k);
                let (x, dx, dm) = if xm1 > x00 {
                    (xm1, xm1 - x00, cells.dm[k - 1])
                } else {
                    (x00, -(x00 - xm1), cells.dm[k])
                };
                if x < 1.0e-5 {
                    continue;
                }
                if CUSHION * dt * dx * siglim > dm * x {
                    siglim = dm * x / (dt * dx * CUSHION);
                }
            }
            let new = if siglim > lim * sig[k] {
                siglim
            } else {
                lim * sig[k]
            };
            #[allow(clippy::float_cmp)]
            if new != sig[k] {
                changed += 1;
            }
            sig[k] = new;
        }
        changed
    }
}
