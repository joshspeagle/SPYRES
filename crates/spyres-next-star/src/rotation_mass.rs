// SPDX-License-Identifier: GPL-3.0-or-later
//! Specific angular momentum through a try's mass change (`#2225`, rotation
//! slice S2 step 1a): MESA `26.4.1`'s `do_adjust_mass` for `j_rot`
//! (`star/private/adjust_mass.f90`), for mass loss.
//!
//! MESA keeps the surface `j_rot` before the change (`:221-224`), measures
//! the angular momentum in the mass it removes from the old `j_rot`
//! (`angular_momentum_removed`, `:296, 527-552`), revises the cell masses
//! (`revise_q_and_dq`), and then sets `j_rot` again in every cell down to
//! `k_const_mass` by averaging the old `j_rot` over the new point-centred
//! mass intervals (`set_omega_adjust_mass`, `set1_omega`, `:432-437,
//! 1114-1471`). With `do_adjust_J_lost` (the default) it then scales `j_rot`
//! above `q = adjust_J_q` so that the star loses `j_rot(1)` per unit of mass
//! lost (`adjust_J_lost`, `:444-450, 1476-1571`).
//!
//! `i_rot` and `omega`, which MESA also sets here (`set1_irot`), are not
//! state in this engine and are formed again from `j_rot` where they are
//! read; `w_div_w_crit_roche`, which `set1_irot` keeps local, is not
//! stored by the mass change in MESA either.
//!
//! Not ported, refused by name: mass gain (the accreted material's
//! `omega` or `accreted_material_j`, `:1173-1206`), and the
//! `other_j_for_adjust_J_lost` hook (`:1497-1503`).

/// The controls of `adjust_J_lost` (`star/defaults/controls.defaults:4077-4124`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JLostControls {
    /// `do_adjust_J_lost` (default on).
    pub do_adjust: bool,
    /// `adjust_J_fraction` (default `1`).
    pub fraction: f64,
    /// `min_q_for_adjust_J_lost` (default `0.995`).
    pub min_q: f64,
    /// `min_J_div_delta_J` (default `3`).
    pub min_j_div_delta_j: f64,
}

impl Default for JLostControls {
    fn default() -> Self {
        Self {
            do_adjust: true,
            fraction: 1.0,
            min_q: 0.995,
            min_j_div_delta_j: 3.0,
        }
    }
}

/// One try's mass change as `set_omega_adjust_mass` reads it (1-based
/// MESA quantities named; slices surface first, length `nz`).
#[derive(Debug, Clone, Copy)]
pub struct MassChange<'a> {
    /// Cell masses before the change (`old_cell_mass`, g).
    pub old_dm: &'a [f64],
    /// Cell masses after it as MESA's `new_cell_mass` holds them
    /// (`:339-341, 414-416`): the revised masses above `k_const_mass`, the
    /// old ones from it inward (g).
    pub new_dm: &'a [f64],
    /// Revised cell masses (`s% dm` after `revise_q_and_dq`, g), which
    /// `adjust_J_lost` reads.
    pub dm: &'a [f64],
    /// Revised exterior mass fractions (`s% q`, `q[0] = 1`).
    pub q: &'a [f64],
    /// 0-based index of MESA's 1-based `k_const_mass`.
    pub k_const_mass: usize,
    /// Signed mass change (g, negative for loss).
    pub delta_m: f64,
    /// Total mass before the change (`old_mstar`, g, the centre included).
    pub old_mstar: f64,
    /// Total mass after it (`s% mstar`, g).
    pub new_mstar: f64,
    /// Mass inside the inner boundary (`M_center`, g).
    pub m_center: f64,
}

/// What the mass change did to `j_rot`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JMassChange {
    /// `s% angular_momentum_removed` as the change set it
    /// (g cm^2 s^-1).
    pub j_removed: f64,
    /// The angular momentum the star lost (g cm^2 s^-1): `actual_J_lost`
    /// when `adjust_J_lost` scaled `j_rot` (`:1519-1521`), otherwise
    /// [`Self::j_removed`]; the try's angular-momentum ledger reads it
    /// ([`crate::rotation::JLedger`]).
    pub j_lost: f64,
    /// `s% adjust_J_q` as `adjust_J_lost` set it: the `q` above which it
    /// scaled `j_rot` (`1` when it had nothing to do); `None` with
    /// `do_adjust_J_lost` off, where MESA leaves the value unchanged. The
    /// `adjust_J_q` timestep limit reads it.
    pub adjust_j_q: Option<f64>,
    /// How many contained intervals [`clip_overshoot`] clipped (MESA adds
    /// the overshoot there instead, `#244`).
    pub overshoots: usize,
}

/// `j_rot` (cm^2 s^-1, per cell) through the mass change `c`, as
/// `do_adjust_mass` sets it for mass loss.
///
/// # Errors
///
/// Mass gain or `other_j_for_adjust_J_lost` (not ported), inputs of
/// different lengths, fewer than three cells, and every failure MESA
/// reports there (`set1_omega` and `adjust_J_lost` with `ierr /= 0`; a
/// `j_rot` that is not finite, where MESA stops on a bad `omega`,
/// `:1209-1227`).
pub fn carry_j_rot(
    j_rot: &mut [f64],
    c: &MassChange<'_>,
    controls: &JLostControls,
) -> Result<JMassChange, String> {
    let nz = j_rot.len();
    for (what, n) in [
        ("old_dm", c.old_dm.len()),
        ("new_dm", c.new_dm.len()),
        ("dm", c.dm.len()),
        ("q", c.q.len()),
    ] {
        if n != nz {
            return Err(format!(
                "rotation mass change: {n} {what} for {nz} j_rot"
            ));
        }
    }
    if nz < 3 || c.k_const_mass >= nz {
        return Err(format!(
            "rotation mass change: nz = {nz}, k_const_mass = {}",
            c.k_const_mass + 1
        ));
    }
    if c.delta_m == 0.0 {
        return Ok(JMassChange {
            j_removed: 0.0,
            j_lost: 0.0,
            adjust_j_q: None,
            overshoots: 0,
        });
    }
    if c.delta_m > 0.0 {
        return Err(
            "rotation with mass gain: the accreted material's \
                    angular momentum (adjust_mass.f90:1173-1206) is not ported"
                .into(),
        );
    }
    // `:221-224`, `:296`: both from the old `j_rot`.
    let starting_j_rot_surf = j_rot[0];
    let j_removed = angular_momentum_removed(c.old_dm, j_rot, c.delta_m);
    let overshoots = set_omega_adjust_mass(j_rot, c)?;
    let (adjust_j_q, j_lost) = if controls.do_adjust {
        let (q, lost) =
            adjust_j_lost(j_rot, c, starting_j_rot_surf, j_removed, controls)?;
        (Some(q), lost)
    } else {
        (None, j_removed)
    };
    Ok(JMassChange {
        j_removed,
        j_lost,
        adjust_j_q,
        overshoots,
    })
}

/// The weight of an old interval that lies wholly inside the new one, when
/// adding it takes the running sum `sum + d` past the new interval's size
/// `target` by rounding: `(weight, new running sum, whether it did)`.
///
/// Departure from MESA (#244): MESA sets `d = d - (target - sum')` with
/// `sum' = sum + d` already past `target` (`adjust_mass.f90:1385-1388`,
/// `mesh_adjust.f90:2033-2037`), which adds the overshoot to the weight
/// instead of removing it; here the weight is `d - (sum' - target)`, so
/// the weights sum to `target` to one rounding, as the comment there
/// ("dq too large -- numerical roundoff problems") intends.
#[must_use]
pub fn clip_overshoot(d: f64, sum: f64, target: f64) -> (f64, f64, bool) {
    let next = sum + d;
    if next > target {
        (d - (next - target), target, true)
    } else {
        (d, next, false)
    }
}

/// `angular_momentum_removed` (`:527-552`): the old `j_rot` over the
/// point-centred mass intervals, from the surface down to `-delta_m`.
#[must_use]
#[allow(clippy::similar_names)]
pub fn angular_momentum_removed(
    old_dm: &[f64],
    j_rot: &[f64],
    delta_m: f64,
) -> f64 {
    let dm_lost = -delta_m;
    let (mut dm00, mut dm_sum, mut j) = (0.0_f64, 0.0_f64, 0.0_f64);
    for k in 0..old_dm.len() {
        let dmm1 = dm00;
        dm00 = old_dm[k];
        let mut dm = 0.5 * (dmm1 + dm00);
        if dm_sum + dm > dm_lost {
            dm = dm_lost - dm_sum;
            dm_sum = dm_lost;
        } else {
            dm_sum += dm;
        }
        j += dm * j_rot[k];
        #[allow(clippy::float_cmp)]
        if dm_sum == dm_lost {
            break;
        }
    }
    j
}

/// `set_omega_adjust_mass` for mass loss (`:1114-1229`,
/// `k_below_just_added = 1`): `set1_omega` in cells `1..=k_const_mass`;
/// returns how many times [`clip_overshoot`] removed an overshoot.
fn set_omega_adjust_mass(
    j_rot: &mut [f64],
    c: &MassChange<'_>,
) -> Result<usize, String> {
    let nz = j_rot.len();
    let (old_m, new_m) = (c.old_dm, c.new_dm);
    let mut old_xout = vec![0.0_f64; nz];
    let mut new_xout = vec![0.0_f64; nz];
    let mut old_dmbar = vec![0.0_f64; nz];
    let mut new_dmbar = vec![0.0_f64; nz];
    // `rxm_old(1) = 0`, `rxm_new(1) = -delta_m` (`:405-407`).
    new_xout[0] = -c.delta_m;
    old_dmbar[0] = old_m[0] / 2.0;
    new_dmbar[0] = new_m[0] / 2.0;
    for k in 1..nz {
        old_xout[k] = old_xout[k - 1] + old_dmbar[k - 1];
        new_xout[k] = new_xout[k - 1] + new_dmbar[k - 1];
        old_dmbar[k] = (old_m[k - 1] + old_m[k]) / 2.0;
        new_dmbar[k] = (new_m[k - 1] + new_m[k]) / 2.0;
    }
    old_dmbar[nz - 1] = old_m[nz - 2] / 2.0 + old_m[nz - 1];
    new_dmbar[nz - 1] = new_m[nz - 2] / 2.0 + new_m[nz - 1];
    let old_j = j_rot.to_vec();
    // `mmax = max(old_mstar, new_mstar)` (`:398`).
    let mmax = if c.old_mstar > c.new_mstar {
        c.old_mstar
    } else {
        c.new_mstar
    };
    let i = Intervals {
        old_xout: &old_xout,
        new_xout: &new_xout,
        old_dmbar: &old_dmbar,
        new_dmbar: &new_dmbar,
        old_j: &old_j,
        mmax,
        m_center: c.m_center,
    };
    let mut hits = 0;
    for (k, j) in j_rot.iter_mut().enumerate().take(c.k_const_mass + 1) {
        let (v, h) = i.set1_omega(k)?;
        *j = v;
        hits += h;
    }
    if let Some(k) = j_rot.iter().position(|j| !j.is_finite()) {
        return Err(format!(
            "set_omega_adjust_mass: j_rot({}) = {} (MESA stops on a bad omega, \
             adjust_mass.f90:1209-1227)",
            k + 1,
            j_rot[k]
        ));
    }
    Ok(hits)
}

/// The point-centred mass intervals of `set1_omega`.
struct Intervals<'a> {
    old_xout: &'a [f64],
    new_xout: &'a [f64],
    old_dmbar: &'a [f64],
    new_dmbar: &'a [f64],
    old_j: &'a [f64],
    mmax: f64,
    m_center: f64,
}

impl Intervals<'_> {
    /// `set1_omega` (`:1261-1471`) for mass loss: the new `j_rot` of cell
    /// `k` (0-based).
    fn set1_omega(&self, k: usize) -> Result<(f64, usize), String> {
        let nz = self.old_xout.len();
        let (ox, od, oj) = (self.old_xout, self.old_dmbar, self.old_j);
        let fail = |why: &str| format!("set1_omega at cell {}: {why}", k + 1);
        let xm_outer = self.new_xout[k];
        let new_point_dmbar = if k + 1 == nz {
            self.mmax - xm_outer - self.m_center
        } else {
            self.new_dmbar[k]
        };
        let xm_inner = xm_outer + new_point_dmbar;
        if xm_outer < ox[0] {
            // Accreted material in the new interval (`:1297-1308`): only
            // with mass gain, refused before.
            return Err(fail("accreted material with mass loss"));
        }
        // `k_outer` with `old_xout(k_outer) <= xm_outer < old_xout(k_outer+1)`
        // (`:1310-1340`, `binary_search` on the increasing `old_xout`).
        let k_outer = if xm_outer >= ox[nz - 1] {
            nz - 1
        } else {
            let p = ox.partition_point(|&x| x <= xm_outer);
            if p == 0 {
                return Err(fail("no old interval holds xm_outer"));
            }
            p - 1
        };
        let (mut dm_sum, mut j_tot, mut hits) = (0.0_f64, 0.0_f64, 0);
        for kk in k_outer..nz {
            let xm0 = ox[kk];
            if xm0 >= xm_inner {
                if dm_sum < new_point_dmbar && kk > 0 {
                    // `:1360-1365`.
                    let dm = new_point_dmbar - dm_sum;
                    dm_sum = new_point_dmbar;
                    j_tot += oj[kk - 1] * dm;
                }
                break;
            }
            let xm1 = if kk + 1 == nz {
                self.mmax - self.m_center
            } else {
                ox[kk + 1]
            };
            if xm1 < xm_outer {
                return Err(fail("xm1 < xm_outer"));
            }
            if xm0 >= xm_outer && xm1 <= xm_inner {
                // The whole old interval is in the new one (`:1383-1393`).
                // Departure from MESA (#244): the overshoot is removed from
                // the weight, not added ([`clip_overshoot`]).
                let (dm, sum, hit) =
                    clip_overshoot(od[kk], dm_sum, new_point_dmbar);
                dm_sum = sum;
                hits += usize::from(hit);
                j_tot += oj[kk] * dm;
            } else if xm0 <= xm_outer && xm1 >= xm_inner {
                // The whole new interval is in the old one (`:1395-1399`).
                let dm = self.new_dmbar[k];
                dm_sum += dm;
                j_tot += oj[kk] * dm;
            } else {
                // Part of the old interval (`:1401-1431`).
                let dm = if xm_inner <= xm1 {
                    let dm = new_point_dmbar - dm_sum;
                    dm_sum = new_point_dmbar;
                    dm
                } else {
                    let mut dm = if xm1 - xm_outer > 0.0 {
                        xm1 - xm_outer
                    } else {
                        0.0
                    };
                    if dm_sum + dm > new_point_dmbar {
                        dm = new_point_dmbar - dm_sum;
                    }
                    dm_sum += dm;
                    dm
                };
                j_tot += oj[kk] * dm;
                if dm <= 0.0 {
                    return Err(fail("dm <= 0"));
                }
            }
            if dm_sum >= new_point_dmbar {
                dm_sum = new_point_dmbar;
                break;
            }
        }
        #[allow(clippy::float_cmp)]
        if dm_sum != new_point_dmbar {
            if k + 1 == nz {
                j_tot += oj[nz - 1] * (new_point_dmbar - dm_sum);
            } else {
                return Err(fail("the old intervals do not cover the new one"));
            }
        }
        Ok((j_tot / new_point_dmbar, hits))
    }
}

/// `adjust_J_lost` (`:1476-1571`): `j_rot` above `q = adjust_J_q` scaled
/// by `frac (q - adjust_J_q) + 1`, so that the star loses
/// `adjust_J_fraction * mass_lost * j_rot_surf` with
/// the rest from `angular_momentum_removed`; returns `adjust_J_q` and the
/// angular momentum lost (`actual_J_lost`, or `j_removed` when it had
/// nothing to do).
#[allow(clippy::similar_names)]
fn adjust_j_lost(
    j_rot: &mut [f64],
    c: &MassChange<'_>,
    starting_j_rot_surf: f64,
    j_removed: f64,
    ctl: &JLostControls,
) -> Result<(f64, f64), String> {
    let nz = j_rot.len();
    // `mass_lost = s% mstar_old - s% mstar` (`:1491`).
    let mass_lost = c.old_mstar - c.new_mstar;
    if mass_lost <= 0.0 {
        return Ok((1.0, j_removed));
    }
    let actual_j_lost = ctl.fraction * mass_lost * starting_j_rot_surf
        + (1.0 - ctl.fraction) * j_removed;
    let delta_j = actual_j_lost - j_removed;
    if delta_j == 0.0 {
        return Ok((1.0, actual_j_lost));
    }
    let (mut dm00, mut j) = (0.0_f64, 0.0_f64);
    let mut last_k = nz - 1;
    for k in 0..nz {
        let dmm1 = dm00;
        dm00 = c.dm[k];
        let dm = 0.5 * (dmm1 + dm00);
        j += dm * j_rot[k];
        if j < ctl.min_j_div_delta_j * delta_j.abs() || c.q[k] > ctl.min_q {
            continue;
        }
        last_k = k;
        break;
    }
    if last_k == nz - 1 {
        return Err("adjust_J_lost: no cell holds min_J_div_delta_J times \
                    the change below min_q_for_adjust_J_lost (ierr = 1)"
            .into());
    }
    let qlast = c.q[last_k];
    let (mut dm00, mut frac) = (0.0_f64, 0.0_f64);
    for k in 0..last_k {
        let dmm1 = dm00;
        dm00 = c.dm[k];
        let dm = 0.5 * (dmm1 + dm00);
        frac += (c.q[k] - qlast) * j_rot[k] * dm;
    }
    let frac = -delta_j / frac;
    for k in 0..last_k {
        // `jnew = (frac*(q(k)-qlast)+1)*j_rot(k)` (`:1563`).
        j_rot[k] *= frac * (c.q[k] - qlast) + 1.0;
    }
    if let Some(k) = j_rot.iter().position(|v| !v.is_finite()) {
        return Err(format!("adjust_J_lost: j_rot({}) = {}", k + 1, j_rot[k]));
    }
    Ok((qlast, actual_j_lost))
}

/// `j_rot` (cm^2 s^-1) on a remeshed mesh, as MESA's `adjust_omega` and
/// `adjust1_omega` set it (`star/private/mesh_adjust.f90:232-243,
/// 1927-2112`; `#2225`, rotation slice S2 step 1b): each new cell's `j_rot`
/// is the old `j_rot` averaged over the old point-centred intervals its
/// own interval overlaps.
///
/// `old_dq` and `new_dq` are the old and new cell sizes and `total` the
/// size of the whole star in the same unit (MESA: `dq`, total `1`; this
/// engine's remesh passes cell masses in g and the star's mass), surface
/// first; the coordinates start at `0` at the surface (MESA's `xq(1)`,
/// which is `0`). The point intervals are MESA's `dqbar`
/// (`mesh_adjust.f90:139-152`): `dq_1 / 2` at the surface, `(dq_{k-1} +
/// dq_k) / 2` inside and `dq_{nz-1} / 2 + dq_nz` at the centre, and their
/// outer ends `xout` the running sums (`:159-167`). `comes_from[k]` is the
/// old cell new cell `k` comes from (a kept or merged cell's first old
/// cell, a split cell's parent), where the search starts (`:1996-2004`).
///
/// Departure from MESA (#244): MESA's `dq too large` correction
/// (`:2033-2037`) adds the overshoot to the weight; here it is removed
/// ([`clip_overshoot`]).
/// `w_div_w_crit_roche`, `i_rot` and `omega`, which `adjust1_omega` also
/// sets (`:2098-2103`), are not state here; the tidal blend of `i_rot`
/// that reads `omega` before it is set (deferred issue `#1780`) needs a
/// binary's hook, which this engine's single star does not have.
///
/// # Errors
///
/// Lengths that disagree, fewer than two cells, and MESA's `ierr = -1`
/// paths (`:2031, 2079`).
pub fn adjust_omega(
    old_dq: &[f64],
    new_dq: &[f64],
    totals: (f64, f64),
    comes_from: &[usize],
    old_j: &[f64],
) -> Result<Vec<f64>, String> {
    adjust_omega_counted(old_dq, new_dq, totals, comes_from, old_j)
        .map(|(j, _)| j)
}

/// [`adjust_omega`], with the new cells (0-based) where
/// [`clip_overshoot`] clipped a contained interval.
///
/// # Errors
///
/// As [`adjust_omega`].
pub fn adjust_omega_counted(
    old_dq: &[f64],
    new_dq: &[f64],
    (old_total, new_total): (f64, f64),
    comes_from: &[usize],
    old_j: &[f64],
) -> Result<(Vec<f64>, Vec<usize>), String> {
    let (no, nn) = (old_dq.len(), new_dq.len());
    if old_j.len() != no || comes_from.len() != nn || no < 2 || nn < 2 {
        return Err(format!(
            "adjust_omega: {no} old cells, {} j_rot, {nn} new cells, {} sources",
            old_j.len(),
            comes_from.len()
        ));
    }
    if let Some(k) = comes_from.iter().position(|&c| c >= no) {
        return Err(format!(
            "adjust_omega: new cell {k} comes from beyond {no}"
        ));
    }
    let (old_dqbar, old_xout) = point_intervals(old_dq);
    let (new_dqbar, new_xout) = point_intervals(new_dq);
    let mut out = Vec::with_capacity(nn);
    let mut hits = Vec::new();
    for k in 0..nn {
        let (j, h) = adjust1_omega(
            k,
            (&old_xout, &old_dqbar, old_total),
            (&new_xout, &new_dqbar, new_total),
            comes_from,
            old_j,
        )?;
        out.push(j);
        if h > 0 {
            hits.push(k);
        }
    }
    Ok((out, hits))
}

/// MESA's `dqbar` and `xout` of cells `dq` (`mesh_adjust.f90:139-167`),
/// `xout` from `0`.
fn point_intervals(dq: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = dq.len();
    let mut dqbar = vec![0.0; n];
    for k in 1..n - 1 {
        dqbar[k] = 0.5 * (dq[k - 1] + dq[k]);
    }
    dqbar[0] = 0.5 * dq[0];
    dqbar[n - 1] = 0.5 * dq[n - 2] + dq[n - 1];
    let mut xout = vec![0.0; n];
    for k in 1..n {
        xout[k] = xout[k - 1] + dqbar[k - 1];
    }
    (dqbar, xout)
}

/// `adjust1_omega` (`mesh_adjust.f90:1955-2112`) for new cell `k`
/// (0-based); `(xout, dqbar, total)` of the old and the new mesh.
#[allow(clippy::similar_names)]
fn adjust1_omega(
    k: usize,
    (oxout, odqbar, old_total): (&[f64], &[f64], f64),
    (nxout, ndqbar, new_total): (&[f64], &[f64], f64),
    comes_from: &[usize],
    old_j: &[f64],
) -> Result<(f64, usize), String> {
    let (no, nn) = (oxout.len(), nxout.len());
    let fail = |why: &str| format!("adjust1_omega at cell {}: {why}", k + 1);
    let xq_outer = nxout[k];
    let new_point_dqbar = ndqbar[k];
    let xq_inner = if k + 1 < nn {
        xq_outer + new_point_dqbar
    } else {
        new_total
    };
    let (mut dq_sum, mut j_tot, mut hits) = (0.0_f64, 0.0_f64, 0);
    let k_outer = if xq_outer >= oxout[no - 1] {
        no - 1
    } else if k == 0 {
        0
    } else {
        comes_from[k - 1]
    };
    for kk in k_outer..no {
        let xq1 = if kk + 1 == no {
            old_total
        } else {
            oxout[kk + 1]
        };
        if xq1 <= xq_outer {
            continue;
        }
        let xq0 = oxout[kk];
        if xq0 >= xq_inner {
            if dq_sum < new_point_dqbar && kk > 0 {
                // `:2014-2019`.
                let dq = new_point_dqbar - dq_sum;
                dq_sum = new_point_dqbar;
                j_tot += old_j[kk - 1] * dq;
            }
            break;
        }
        if xq1 < xq_outer {
            return Err(fail("xq1 < xq_outer"));
        }
        if xq0 >= xq_outer && xq1 <= xq_inner {
            // The whole old interval is in the new one (`:2028-2039`).
            // Departure from MESA (#244): the overshoot is removed from the
            // weight, not added ([`clip_overshoot`]).
            let (dq, sum, hit) =
                clip_overshoot(odqbar[kk], dq_sum, new_point_dqbar);
            dq_sum = sum;
            hits += usize::from(hit);
            j_tot += old_j[kk] * dq;
        } else if xq0 <= xq_outer && xq1 >= xq_inner {
            // The whole new interval is in the old one (`:2041-2045`).
            let dq = ndqbar[k];
            dq_sum += dq;
            j_tot += old_j[kk] * dq;
        } else {
            // Part of the old interval (`:2047-2082`).
            let dq = if xq_inner <= xq1 {
                let dq = new_point_dqbar - dq_sum;
                dq_sum = new_point_dqbar;
                dq
            } else {
                let mut dq = if xq1 - xq_outer > 0.0 {
                    xq1 - xq_outer
                } else {
                    0.0
                };
                if dq_sum + dq > new_point_dqbar {
                    dq = new_point_dqbar - dq_sum;
                }
                dq_sum += dq;
                dq
            };
            j_tot += old_j[kk] * dq;
            if dq <= 0.0 {
                return Err(fail("dq <= 0"));
            }
        }
        if dq_sum >= new_point_dqbar {
            break;
        }
    }
    Ok((j_tot / dq_sum, hits))
}
