// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's convective premixing (`#2225`; `do_conv_premix`,
//! `star/private/conv_premix.f90:82-182`): before the structure solve of
//! each try, every convective boundary is advanced one cell at a time,
//! the boundary with the shortest mixing time first, each new cell mixed
//! into the zone at its own gas pressure and temperature (or density and
//! temperature), until the face just inside the boundary stops being
//! convective.
//!
//! The search is MESA's and independent of the microphysics, which comes
//! through [`PremixCells`]: the cells' composition, mean molecular weight
//! and, at the faces, the mixing class, convective velocity and mixing
//! length after an update. MESA's options `conv_premix_avoid_increase`,
//! `conv_premix_time_factor` and `conv_premix_dump_snapshots` are not
//! ported (refused by name at intake), so the burn data
//! (`set_burn_data_`, `:1019-1117`) and the abundance data the first
//! reads (`set_abund_data_`, `:1120-1154`) are not formed.
//!
//! Each boundary advances by single cells, and every advance re-evaluates
//! the whole zone, so the cost grows with the zone's size times the cells
//! it gains, and the result depends on the mesh; a later departure may
//! advance by more than one cell. This version follows MESA.

/// The settings of convective premixing (`#2225`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PremixSettings {
    /// The energy the composition change releases at fixed `P_gas` and
    /// `T` is heat (`do_premix_heating`, MESA's default; `eps_pre_mix`,
    /// `star/private/evolve.f90:609-620`, `hydro_energy.f90:259`).
    pub heating: bool,
    /// The stage searches on its fast path, lazy face updates at MESA's
    /// search tolerance with a check at the end
    /// ([`crate::premix_cells::LabPremix::set_fast`]); off: on the exact
    /// path, for checks.
    pub lazy: bool,
}

/// Fewest and most subcells the new cell is divided into
/// (`N_SUB_INI`, `N_SUB_MAX`, `star/private/conv_premix.f90:281-282`).
const N_SUB_INI: usize = 1;
const N_SUB_MAX: usize = 1024;

/// Fortran `MIN(dst, src)` as compiled (`minsd src, dst`).
#[inline]
fn min_f(dst: f64, src: f64) -> f64 {
    if dst < src {
        dst
    } else {
        src
    }
}

/// Fortran `MAX(dst, src)` as compiled (`maxsd src, dst`).
#[inline]
fn max_f(dst: f64, src: f64) -> f64 {
    if dst > src {
        dst
    } else {
        src
    }
}

/// The cells premixing works on, zone 0 at the surface; face `k` is the
/// outer face of cell `k`.
///
/// [`PremixCells::update`] puts the composition of cells `kc_t..=kc_b`
/// into their microphysics (MESA's `update_model_`, `:1283-1350`): the
/// EOS at the cell's gas pressure and temperature, or density and
/// temperature, then the opacity, then convection at faces
/// `kc_t + 1 ..= kc_b` with the composition term of the Ledoux criterion
/// zero (premixing zeroes it on every face it evaluates, `:421-425`).
pub trait PremixCells {
    /// What [`PremixCells::save`] keeps.
    type Saved;

    /// Number of cells.
    fn nz(&self) -> usize;

    /// Number of species.
    fn species(&self) -> usize;

    /// Cell masses (g).
    fn dm(&self) -> &[f64];

    /// Radius of face `k` (cm).
    fn r(&self, k: usize) -> f64;

    /// Gravity at face `k` (cm s^-2).
    fn grav(&self, k: usize) -> f64;

    /// Mean molecular weight of cell `k`.
    fn mu(&self, k: usize) -> f64;

    /// Whether face `k` is convective (MESA's `mlt_mixing_type`).
    fn convective(&self, k: usize) -> bool;

    /// Convective velocity at face `k` (cm s^-1).
    fn vc(&self, k: usize) -> f64;

    /// Mixing length at face `k` (cm).
    fn mixing_length(&self, k: usize) -> f64;

    /// Mass fractions, cell-major (`xa[k * species + l]`).
    fn xa(&self) -> &[f64];

    /// Mass fractions, writable.
    fn xa_mut(&mut self) -> &mut [f64];

    /// Puts the composition of cells `kc_t..=kc_b` into the cells and
    /// faces `kc_t + 1 ..= kc_b` (see the trait).
    ///
    /// # Errors
    ///
    /// On a failure of the microphysics (MESA stops).
    fn update(&mut self, kc_t: usize, kc_b: usize) -> Result<(), String>;

    /// Keeps cells `kc_t..=kc_b` (composition included) and faces
    /// `kc_t + 1 ..= kc_b` (`save_model_`, `:1445-1500`).
    fn save(&self, kc_t: usize, kc_b: usize) -> Self::Saved;

    /// Puts back what [`PremixCells::save`] kept (`restore_model_`, `:1503-1559`).
    fn restore(&mut self, saved: &Self::Saved);
}

/// A convective zone and its two boundaries (`zone_info`, `:46-62`).
#[derive(Debug, Clone)]
struct Zone {
    /// Top and bottom cells (inclusive).
    kc_t: usize,
    kc_b: usize,
    /// Convective velocity just inside each boundary (cm s^-1).
    vc_t: f64,
    vc_b: f64,
    /// Penetration velocity at each boundary (cm s^-1).
    vp_t: f64,
    vp_b: f64,
    /// Time each boundary has taken so far (s).
    dt_t: f64,
    dt_b: f64,
    /// Whether each boundary may still advance.
    sel_t: bool,
    sel_b: bool,
}

impl Zone {
    const fn new(kc_t: usize, kc_b: usize, vc_t: f64, vc_b: f64) -> Self {
        Self {
            kc_t,
            kc_b,
            vc_t,
            vc_b,
            vp_t: 0.0,
            vp_b: 0.0,
            dt_t: 0.0,
            dt_b: 0.0,
            sel_t: false,
            sel_b: false,
        }
    }
}

/// What one premixing call did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PremixReport {
    /// Cells absorbed, over all boundaries.
    pub absorbed: usize,
    /// Boundary advances begun (absorbed or turned back).
    pub advances: usize,
    /// Calls of [`PremixCells::update`].
    pub updates: usize,
    /// Cells those calls covered.
    pub cells_updated: usize,
    /// Doublings of the subcell count (`n_sub`).
    pub refinements: usize,
    /// Splits of a zone by an interior face that stopped convecting.
    pub splits: usize,
    /// Largest change of a species' total mass over the call, relative
    /// to the total of all species.
    pub max_species_change: f64,
}

/// MESA's `do_conv_premix` (`:82-182`) on `cells`.
///
/// # Errors
///
/// On a failure of the microphysics, or a zone table MESA would stop on
/// (`validate_zone_info_`, `:1157-1249`).
pub fn conv_premix<C: PremixCells>(
    cells: &mut C,
) -> Result<PremixReport, String> {
    let mut rep = PremixReport::default();
    let nz = cells.nz();
    let sp = cells.species();
    if nz < 2 || sp == 0 {
        return Ok(rep);
    }
    let totals = |c: &C| -> Vec<f64> {
        let (dm, xa) = (c.dm(), c.xa());
        (0..sp)
            .map(|l| (0..nz).map(|k| dm[k] * xa[k * sp + l]).sum())
            .collect()
    };
    let before = totals(cells);

    let mut zi = create_zone_info(cells, 0, nz - 1)?;
    for z in &mut zi {
        set_penetration_velocities(cells, z)?;
        z.dt_t = 0.0;
        z.dt_b = 0.0;
        z.sel_t = z.kc_t != 0;
        z.sel_b = z.kc_b != nz - 1;
    }

    loop {
        validate_zone_info(cells, &zi)?;
        if !zi.iter().any(|z| z.sel_t || z.sel_b) {
            break;
        }
        // The boundary with the shortest mixing time (`:148-159`).
        let (mut best_i, mut best_t, mut best_dt) = (0, true, f64::INFINITY);
        for (i, z) in zi.iter().enumerate() {
            let dr = cells.r(z.kc_t + 1) - cells.r(z.kc_b);
            let dt_t = if z.sel_t { dr / z.vc_t } else { f64::MAX };
            let dt_b = if z.sel_b { dr / z.vc_b } else { f64::MAX };
            let dt_min = min_f(dt_t, dt_b);
            if dt_min < best_dt {
                best_dt = dt_min;
                best_i = i;
                best_t = dt_t < dt_b;
            }
        }
        let mut i_bdy = best_i;
        advance_bdy(cells, &mut zi, &mut i_bdy, best_t, &mut rep)?;
    }

    let after = totals(cells);
    let all: f64 = before.iter().sum();
    rep.max_species_change = before
        .iter()
        .zip(&after)
        .map(|(b, a)| (a - b).abs() / all)
        .fold(0.0, f64::max);
    Ok(rep)
}

/// `advance_bdy_` (`:185-269`) without the snapshots.
fn advance_bdy<C: PremixCells>(
    cells: &mut C,
    zi: &mut Vec<Zone>,
    i_bdy: &mut usize,
    t_bdy: bool,
    rep: &mut PremixReport,
) -> Result<(), String> {
    let nz = cells.nz();
    loop {
        if zi.is_empty() || *i_bdy >= zi.len() {
            break;
        }
        let z = &mut zi[*i_bdy];
        if t_bdy && z.kc_t == 0 {
            z.sel_t = false;
        } else if !t_bdy && z.kc_b == nz - 1 {
            z.sel_b = false;
        }
        if (t_bdy && !z.sel_t) || (!t_bdy && !z.sel_b) {
            break;
        }
        rep.advances += 1;
        if advance_bdy_by_one_cell(cells, zi, i_bdy, t_bdy, rep)? {
            rep.absorbed += 1;
        }
    }
    Ok(())
}

/// [`PremixCells::update`], counted.
fn update<C: PremixCells>(
    cells: &mut C,
    kc_t: usize,
    kc_b: usize,
    rep: &mut PremixReport,
) -> Result<(), String> {
    rep.updates += 1;
    rep.cells_updated += kc_b + 1 - kc_t;
    cells.update(kc_t, kc_b)
}

/// `advance_bdy_by_one_cell_` (`:272-640`), without the time limit and
/// the fuel-increase check. Returns whether the cell was absorbed.
#[allow(clippy::too_many_lines)]
fn advance_bdy_by_one_cell<C: PremixCells>(
    cells: &mut C,
    zi: &mut Vec<Zone>,
    i_bdy: &mut usize,
    t_bdy: bool,
    rep: &mut PremixReport,
) -> Result<bool, String> {
    let nz = cells.nz();
    let sp = cells.species();

    // The boundary's clock (`:312-370`; the limit `conv_premix_time_factor`
    // is not ported, so every advance is allowed).
    let (dr, vp) = if t_bdy {
        let kc_t = zi[*i_bdy].kc_t;
        (cells.r(kc_t) - cells.r(kc_t + 1), zi[*i_bdy].vp_t)
    } else {
        let kc_b = zi[*i_bdy].kc_b;
        let dr = if kc_b < nz - 1 {
            cells.r(kc_b) - cells.r(kc_b + 1)
        } else {
            cells.r(kc_b)
        };
        (dr, zi[*i_bdy].vp_b)
    };
    let delta_dt = dr / vp;
    if t_bdy {
        zi[*i_bdy].dt_t += delta_dt;
    } else {
        zi[*i_bdy].dt_b += delta_dt;
    }

    let kc_new = if t_bdy {
        zi[*i_bdy].kc_t - 1
    } else {
        zi[*i_bdy].kc_b + 1
    };
    let saved = if t_bdy {
        cells.save(kc_new, zi[*i_bdy].kc_b)
    } else {
        cells.save(zi[*i_bdy].kc_t, kc_new)
    };

    let mut next_sub = N_SUB_INI;
    let mut avg_xa = vec![0.0; sp];
    let (mut kc_t, mut kc_b, mut has_split);
    'refine: loop {
        let n_sub = next_sub;
        kc_t = zi[*i_bdy].kc_t;
        kc_b = zi[*i_bdy].kc_b;
        let mut kf_t = kc_t;
        let mut kf_b = kc_b + 1;
        // The new cell as `n_sub` subcells of its own composition
        // (`:432-438`), absorbed one at a time.
        let xa_new: Vec<f64> =
            cells.xa()[kc_new * sp..(kc_new + 1) * sp].to_vec();
        let mut xa_sub = vec![0.0; sp * n_sub];
        for l in 0..sp {
            xa_sub[l * n_sub..(l + 1) * n_sub].fill(xa_new[l]);
        }
        #[allow(clippy::cast_precision_loss)]
        let m_sub = cells.dm()[kc_new] / n_sub as f64;
        has_split = false;

        for kc_sub in 1..=n_sub {
            // Mass-weighted mean over the zone and the subcells absorbed
            // so far, clipped to [0, 1] and renormalised (`:444-467`).
            {
                let (dm, xa) = (cells.dm(), cells.xa());
                let m_zone: f64 = dm[kc_t..=kc_b].iter().sum();
                #[allow(clippy::cast_precision_loss)]
                let denom = m_zone + m_sub * kc_sub as f64;
                for l in 0..sp {
                    let mut s_zone = 0.0;
                    for k in kc_t..=kc_b {
                        s_zone += dm[k] * xa[k * sp + l];
                    }
                    let mut s_sub = 0.0;
                    for s in 0..kc_sub {
                        s_sub += m_sub * xa_sub[l * n_sub + s];
                    }
                    avg_xa[l] =
                        max_f(min_f((s_zone + s_sub) / denom, 1.0), 0.0);
                }
            }
            let sum_x: f64 = avg_xa.iter().sum();
            for v in &mut avg_xa {
                *v /= sum_x;
            }
            {
                let xa = cells.xa_mut();
                for k in kc_t..=kc_b {
                    xa[k * sp..(k + 1) * sp].copy_from_slice(&avg_xa);
                }
            }
            for l in 0..sp {
                xa_sub[l * n_sub..l * n_sub + kc_sub].fill(avg_xa[l]);
            }

            update(cells, kc_t, kc_b, rep)?;

            // Interior faces that stopped convecting (`:474-524`).
            let n_nc =
                (kf_t + 1..kf_b).filter(|&k| !cells.convective(k)).count();
            if n_nc > 1 && n_sub < N_SUB_MAX {
                next_sub = 2 * n_sub;
                rep.refinements += 1;
                cells.restore(&saved);
                continue 'refine;
            } else if n_nc > 0 {
                has_split = true;
                rep.splits += 1;
                if t_bdy {
                    let kf_hit = (kf_t + 1..kf_b)
                        .find(|&k| !cells.convective(k))
                        .unwrap_or(kf_b - 1);
                    kc_b = kf_hit - 1;
                    kf_b = kc_b + 1;
                } else {
                    let kf_hit = (kf_t + 1..kf_b)
                        .rev()
                        .find(|&k| !cells.convective(k))
                        .unwrap_or(kf_t + 1);
                    kc_t = kf_hit;
                    kf_t = kc_t;
                }
            }
        }
        break 'refine;
    }

    // The new cell takes the mean, and the zone with it is updated
    // (`:541-557`).
    cells.xa_mut()[kc_new * sp..(kc_new + 1) * sp].copy_from_slice(&avg_xa);
    if t_bdy {
        kc_t = kc_new;
    } else {
        kc_b = kc_new;
    }
    update(cells, kc_t, kc_b, rep)?;

    // The face just inside the advancing boundary must still convect
    // (`:600-634`).
    let inside = if t_bdy { kc_t + 1 } else { kc_b };
    if !cells.convective(inside) {
        cells.restore(&saved);
        if t_bdy {
            zi[*i_bdy].sel_t = false;
        } else {
            zi[*i_bdy].sel_b = false;
        }
        return Ok(false);
    }

    update_zone_info(cells, zi, i_bdy, t_bdy, has_split)?;
    Ok(true)
}

/// `create_zone_info_` (`:686-770`): the convective zones within cells
/// `kc_t..=kc_b`, innermost first.
fn create_zone_info<C: PremixCells>(
    cells: &C,
    kc_t: usize,
    kc_b: usize,
) -> Result<Vec<Zone>, String> {
    if kc_t >= kc_b || kc_b >= cells.nz() {
        return Err(format!("conv_premix: invalid cell range {kc_t}..={kc_b}"));
    }
    let mut zi = Vec::new();
    let mut in_conv = cells.convective(kc_b);
    let mut cur_kc_b = kc_b;
    let mut cur_vc_b = if in_conv { cells.vc(kc_b) } else { 0.0 };
    for kf in (kc_t + 1..kc_b).rev() {
        if in_conv && !cells.convective(kf) {
            zi.push(Zone::new(kf, cur_kc_b, cells.vc(kf + 1), cur_vc_b));
            in_conv = false;
        } else if !in_conv && cells.convective(kf) {
            cur_kc_b = kf;
            cur_vc_b = cells.vc(kf);
            in_conv = true;
        }
    }
    if in_conv {
        zi.push(Zone::new(kc_t, cur_kc_b, cells.vc(kc_t + 1), cur_vc_b));
    }
    Ok(zi)
}

/// `update_zone_info_` (`:773-945`) after cell `kc_new` was absorbed.
fn update_zone_info<C: PremixCells>(
    cells: &C,
    zi: &mut Vec<Zone>,
    i_bdy: &mut usize,
    t_bdy: bool,
    has_split: bool,
) -> Result<(), String> {
    let i = *i_bdy;
    if t_bdy {
        zi[i].kc_t -= 1;
        zi[i].vc_t = cells.vc(zi[i].kc_t + 1);
    } else {
        zi[i].kc_b += 1;
        zi[i].vc_b = cells.vc(zi[i].kc_b);
    }
    set_penetration_velocities(cells, &mut zi[i])?;

    // Truncate or remove the neighbouring zone the boundary reached
    // (`:801-868`).
    if t_bdy && i + 1 < zi.len() {
        if zi[i].kc_t == zi[i + 1].kc_b {
            if zi[i + 1].kc_b - zi[i + 1].kc_t > 1 {
                zi[i + 1].kc_b -= 1;
                zi[i + 1].vc_b = cells.vc(zi[i + 1].kc_b);
            } else {
                zi.remove(i + 1);
            }
        }
    } else if !t_bdy && i > 0 && zi[i].kc_b == zi[i - 1].kc_t {
        if zi[i - 1].kc_b - zi[i - 1].kc_t > 1 {
            zi[i - 1].kc_t += 1;
            zi[i - 1].vc_t = cells.vc(zi[i - 1].kc_t + 1);
        } else {
            zi.remove(i - 1);
            *i_bdy -= 1;
        }
    }

    // A split zone is rebuilt from its faces (`:873-928`).
    if has_split {
        let old = zi[*i_bdy].clone();
        let mut new = create_zone_info(cells, old.kc_t, old.kc_b)?;
        let carried = if t_bdy { old.dt_t } else { old.dt_b };
        for z in &mut new {
            if z.kc_t == old.kc_t {
                z.dt_t = old.dt_t;
                z.sel_t = old.sel_t;
            } else {
                z.dt_t = carried;
                z.sel_t = false;
            }
            if z.kc_b == old.kc_b {
                z.dt_b = old.dt_b;
                z.sel_b = old.sel_b;
            } else {
                z.dt_b = carried;
                z.sel_b = false;
            }
            set_penetration_velocities(cells, z)?;
        }
        zi.splice(*i_bdy..=*i_bdy, new);
    }
    Ok(())
}

/// `set_penetration_velocities_` (`:948-1016`): the speed of each
/// boundary after Castellani (1971), slowed where the mean molecular
/// weight jumps outward of it.
fn set_penetration_velocities<C: PremixCells>(
    cells: &C,
    z: &mut Zone,
) -> Result<(), String> {
    let nz = cells.nz();
    if z.kc_b < nz - 1 {
        let (mu_i, mu_e) = (cells.mu(z.kc_b), cells.mu(z.kc_b + 1));
        let kf = z.kc_b;
        let l = cells.mixing_length(kf);
        let z_s = if mu_e - mu_i > f64::EPSILON {
            min_f(
                z.vc_b * z.vc_b / (2.0 * cells.grav(kf) * (1.0 - mu_i / mu_e)),
                l,
            )
        } else {
            l
        };
        z.vp_b = z.vc_b * z_s / l;
    } else {
        z.vp_b = z.vc_b;
    }
    if z.kc_t > 0 {
        let (mu_i, mu_e) = (cells.mu(z.kc_t), cells.mu(z.kc_t - 1));
        let kf = z.kc_t + 1;
        if kf >= nz {
            // MESA reads `mlt_mixing_length(kc_t + 1)` past the array here
            // (`:999-1004`).
            return Err(format!(
                "conv_premix: top boundary cell {} is the innermost cell",
                z.kc_t
            ));
        }
        let l = cells.mixing_length(kf);
        let z_s = if mu_i - mu_e > f64::EPSILON {
            min_f(
                z.vc_t * z.vc_t / (2.0 * cells.grav(kf) * (1.0 - mu_e / mu_i)),
                l,
            )
        } else {
            l
        };
        z.vp_t = z.vc_t * z_s / l;
    } else {
        z.vp_t = z.vc_t;
    }
    Ok(())
}

/// `validate_zone_info_` (`:1157-1249`): where MESA stops, an error.
fn validate_zone_info<C: PremixCells>(
    cells: &C,
    zi: &[Zone],
) -> Result<(), String> {
    let nz = cells.nz();
    for (i, z) in zi.iter().enumerate() {
        let bad = |what: String| Err(format!("conv_premix: zone {i}: {what}"));
        if z.kc_t >= z.kc_b {
            return bad(format!("degenerate, cells {}..={}", z.kc_t, z.kc_b));
        }
        if z.kc_b >= nz {
            return bad(format!("bottom {} outside {nz} cells", z.kc_b));
        }
        if i > 0 && z.kc_b >= zi[i - 1].kc_t {
            return bad(format!("bottom {} overlaps the zone below", z.kc_b));
        }
        if i + 1 < zi.len() && z.kc_t <= zi[i + 1].kc_b {
            return bad(format!("top {} overlaps the zone above", z.kc_t));
        }
        if z.vc_t <= 0.0 || z.vc_b <= 0.0 {
            return bad(format!(
                "convective velocity not positive ({:e}, {:e})",
                z.vc_t, z.vc_b
            ));
        }
        if let Some(k) = (z.kc_t + 1..=z.kc_b).find(|&k| !cells.convective(k)) {
            return bad(format!("face {k} inside the zone does not convect"));
        }
    }
    Ok(())
}
