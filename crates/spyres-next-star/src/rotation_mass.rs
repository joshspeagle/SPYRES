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
    /// `s% adjust_J_q` as `adjust_J_lost` set it: the `q` above which it
    /// scaled `j_rot` (`1` when it had nothing to do); `None` with
    /// `do_adjust_J_lost` off, where MESA leaves the value unchanged. The
    /// `adjust_J_q` timestep limit reads it.
    pub adjust_j_q: Option<f64>,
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
            adjust_j_q: None,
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
    set_omega_adjust_mass(j_rot, c)?;
    let adjust_j_q = if controls.do_adjust {
        Some(adjust_j_lost(
            j_rot,
            c,
            starting_j_rot_surf,
            j_removed,
            controls,
        )?)
    } else {
        None
    };
    Ok(JMassChange {
        j_removed,
        adjust_j_q,
    })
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
/// `k_below_just_added = 1`): `set1_omega` in cells `1..=k_const_mass`.
fn set_omega_adjust_mass(
    j_rot: &mut [f64],
    c: &MassChange<'_>,
) -> Result<(), String> {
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
    for (k, j) in j_rot.iter_mut().enumerate().take(c.k_const_mass + 1) {
        *j = i.set1_omega(k)?;
    }
    if let Some(k) = j_rot.iter().position(|j| !j.is_finite()) {
        return Err(format!(
            "set_omega_adjust_mass: j_rot({}) = {} (MESA stops on a bad omega, \
             adjust_mass.f90:1209-1227)",
            k + 1,
            j_rot[k]
        ));
    }
    Ok(())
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
    fn set1_omega(&self, k: usize) -> Result<f64, String> {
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
        let (mut dm_sum, mut j_tot) = (0.0_f64, 0.0_f64);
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
                let mut dm = od[kk];
                dm_sum += dm;
                if dm_sum > new_point_dmbar {
                    dm -= new_point_dmbar - dm_sum;
                    dm_sum = new_point_dmbar;
                }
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
        Ok(j_tot / new_point_dmbar)
    }
}

/// `adjust_J_lost` (`:1476-1571`): `j_rot` above `q = adjust_J_q` scaled
/// by `frac (q - adjust_J_q) + 1`, so that the star loses
/// `adjust_J_fraction * mass_lost * j_rot_surf` with
/// the rest from `angular_momentum_removed`; returns `adjust_J_q`.
#[allow(clippy::similar_names)]
fn adjust_j_lost(
    j_rot: &mut [f64],
    c: &MassChange<'_>,
    starting_j_rot_surf: f64,
    j_removed: f64,
    ctl: &JLostControls,
) -> Result<f64, String> {
    let nz = j_rot.len();
    // `mass_lost = s% mstar_old - s% mstar` (`:1491`).
    let mass_lost = c.old_mstar - c.new_mstar;
    if mass_lost <= 0.0 {
        return Ok(1.0);
    }
    let actual_j_lost = ctl.fraction * mass_lost * starting_j_rot_surf
        + (1.0 - ctl.fraction) * j_removed;
    let delta_j = actual_j_lost - j_removed;
    if delta_j == 0.0 {
        return Ok(1.0);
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
    Ok(qlast)
}
