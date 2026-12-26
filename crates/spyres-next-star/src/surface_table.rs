// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's `atm_option = 'table'` (`#2225`): the surface pressure and
//! temperature interpolated in a model-atmosphere table, blended with the
//! `T_tau` atmosphere near and beyond the table's edges
//! (`star/private/atm_support.f90`, `get_table`;
//! `atm/private/atm_table.f90`).
//!
//! The interpolation in a table (bicubic in `log g` and `Teff`, monotone
//! cubic across metallicity, `atm/private/table_atm.f90`) comes from a
//! provider in `spyres-next-micro`, [`AtmTableSource`]; this module holds
//! what MESA does around it: the blend weights, the choice of `tau_base`
//! for the `T_tau` part, and the chain from the table's derivatives to the
//! partials in the surface luminosity and radius.

pub use spyres_next_micro::atm_table::{
    AtmTableError, AtmTableName, AtmTableSource, FrozenAtmTables, TableFailure,
    TableGrid, TableValues,
};
use spyres_next_num::{Exact, MathPolicy, Real};

use crate::consts::{A_RAD, FOUR_PI, G, LN10, SIGMA_SB};
use crate::surface::{
    surface_residuals, t_tau_surface, AtmPoint, SurfaceError, TTau,
};

/// The table boundary's settings: the table and the `T_tau` atmosphere
/// it blends with off the table (with `tau_factor` 1, which MESA requires
/// under `'table'`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TableAtm {
    /// `atm_table`.
    pub table: AtmTableName,
    /// The `T_tau` settings (`atm_T_tau_relation`, `atm_T_tau_opacity`,
    /// which MESA reads under `'table'` too) and the surface face's
    /// `mlt_make_surface_no_mixing`.
    pub off_table: TTau,
    /// `atm_off_table_option = 'T_tau'` (`true`) or blank (`false`): with
    /// blank, a state off the table or in its margin is a failure naming
    /// the table ([`TableFailure::OffTable`]) where MESA stops the run
    /// (`get_table`, `star/private/atm_support.f90:621-625`).
    pub off_table_t_tau: bool,
}

/// The blend weights at one surface state: `alfa` for the `T_tau`
/// atmosphere, `beta = 1 - alfa` for the table, with the partials of
/// `alfa` in `log10 Teff` and `log10 g`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Blend {
    /// `alfa`.
    pub alfa: f64,
    /// `beta`.
    pub beta: f64,
    /// `d alfa / d log10 Teff`.
    pub dalfa_dlogteff: f64,
    /// `d alfa / d log10 g`.
    pub dalfa_dlogg: f64,
}

/// MESA's blend weights (`get_table_alfa_beta` in
/// `atm/private/atm_table.f90`): the table inside its grid, the `T_tau`
/// atmosphere outside it, and a linear blend across margins of 0.01 in
/// `log Teff` at the hot edge, 0.01 in `log g` at the high-gravity edge
/// and 0.5 in `log g` at the low-gravity edge (the radial distance in
/// both at a corner). The partials are those of the branch taken.
#[must_use]
pub fn blend(grid: &TableGrid, logteff: f64, logg: f64) -> Blend {
    let ng = grid.logg.len();
    let (logg_min, logg_max) = (grid.logg[0], grid.logg[ng - 1]);
    let index = if logg <= logg_min {
        0
    } else if logg >= logg_max {
        ng - 1
    } else {
        // The last node at or below log g among the first ng - 1.
        grid.logg[..ng - 1]
            .iter()
            .rposition(|&x| x <= logg)
            .unwrap_or(ng - 1)
    };
    let logteff_max = Exact::log10(grid.teff_bound[index]);
    let logteff_min = Exact::log10(grid.teff_min);
    let (logg1, logg2) = (logg_max, logg_max - 0.01);
    let (logg3, logg4) = (logg_min + 0.5, logg_min);
    let (logteff1, logteff2) = (logteff_max, logteff_max - 0.01);
    let (logteff3, logteff4) = (logteff_min, logteff_min);
    // (c, dc/dlog Teff) and (c, dc/dlog g) of the branch.
    let dy_hot = || {
        let d = 1.0 / (logteff1 - logteff2);
        ((logteff - logteff2) * d, d)
    };
    let dy_cold = || {
        let d = 1.0 / (logteff4 - logteff3);
        ((logteff - logteff3) * d, d)
    };
    let dx = || {
        if logg > logg2 {
            let d = 1.0 / (logg1 - logg2);
            ((logg - logg2) * d, d)
        } else {
            let d = 1.0 / (logg4 - logg3);
            ((logg - logg3) * d, d)
        }
    };
    let pure = |alfa: f64| Blend {
        alfa,
        beta: 1.0 - alfa,
        dalfa_dlogteff: 0.0,
        dalfa_dlogg: 0.0,
    };
    let in_y = |(c, d): (f64, f64)| Blend {
        alfa: c,
        beta: 1.0 - c,
        dalfa_dlogteff: d,
        dalfa_dlogg: 0.0,
    };
    let in_x = |(c, d): (f64, f64)| Blend {
        alfa: c,
        beta: 1.0 - c,
        dalfa_dlogteff: 0.0,
        dalfa_dlogg: d,
    };
    let corner = |(cy, dy): (f64, f64), (cx, ddx): (f64, f64)| {
        let rad = Exact::sqrt(cx * cx + cy * cy);
        if rad < 1.0 {
            Blend {
                alfa: rad,
                beta: 1.0 - rad,
                dalfa_dlogteff: cy * dy / rad,
                dalfa_dlogg: cx * ddx / rad,
            }
        } else {
            pure(1.0)
        }
    };
    let inner_g = logg <= logg2 && logg > logg3;
    if logg < logg4 || logg > logg1 || logteff > logteff1 {
        pure(1.0)
    } else if logteff > logteff2 {
        if inner_g {
            in_y(dy_hot())
        } else {
            corner(dy_hot(), dx())
        }
    } else if logteff >= logteff3 {
        if inner_g {
            pure(0.0)
        } else {
            in_x(dx())
        }
    } else if logteff > logteff4 {
        // Not reached: `logteff3 == logteff4` (MESA keeps the branch).
        if inner_g {
            in_y(dy_cold())
        } else {
            corner(dy_cold(), dx())
        }
    } else {
        pure(1.0)
    }
}

/// MESA's `Teff` of the surface: the black body of `max(1, L)` at `r`,
/// `(L / (4 pi r^2 sigma))^(1/4)` in `atm_black_body_T`'s order. The
/// table's derivatives jump at its knots, so `Teff` is formed as MESA
/// forms it.
#[must_use]
pub fn teff_of(lum: f64, r: f64) -> f64 {
    let l = lum.max(1.0);
    Exact::pow(l / (FOUR_PI * r * r * SIGMA_SB), 0.25)
}

/// The table part at a surface state (`eval_table` in
/// `atm/private/atm_table.f90`): `ln T` and `ln P = ln(Pgas + a T^4 / 3)`
/// with their partials in `L` and `ln R` through `Teff ∝ L^(1/4) R^(-1/2)`
/// and `log g = log(G M / R^2)`. The partials include the radiation
/// pressure's dependence on `log g` through `T`, which MESA's chain
/// leaves out (`dPrad_dlnR` there carries only the `Teff` path).
///
/// # Errors
/// [`SurfaceError::NonPositive`] when `L`, `R` or `M` is not positive,
/// [`SurfaceError::NonFinite`] for a non-finite result, and the
/// provider's error as [`SurfaceError::Table`].
pub fn table_point(
    source: &dyn AtmTableSource,
    table: AtmTableName,
    z: f64,
    lum: f64,
    ln_r: f64,
    m: f64,
) -> Result<AtmPoint, SurfaceError> {
    let r = Exact::exp(ln_r);
    if !(lum > 0.0 && r > 0.0 && m > 0.0) {
        return Err(SurfaceError::NonPositive);
    }
    let teff = teff_of(lum, r);
    let logg = Exact::log10(G * m / (r * r));
    table_point_at(source, table, z, lum, ln_r, (teff, logg))
}

/// [`table_point`] at a given `Teff` (K) and `log10 g`, as the surface
/// state forms them (`lum`, `ln_r` positive and consistent with them).
///
/// # Errors
/// As [`table_point`].
pub fn table_point_at(
    source: &dyn AtmTableSource,
    table: AtmTableName,
    z: f64,
    lum: f64,
    ln_r: f64,
    (teff, logg): (f64, f64),
) -> Result<AtmPoint, SurfaceError> {
    let v = source.values(table, z, logg, teff)?;
    let ln_t = Exact::ln(v.t);
    let prad = A_RAD * v.t * v.t * v.t * v.t / 3.0;
    let p = v.pgas + prad;
    let ln_p = Exact::ln(p);
    if !(ln_t.is_finite() && ln_p.is_finite()) {
        return Err(SurfaceError::NonFinite);
    }
    let dlnteff_dlnr = -0.5;
    let dlnteff_dl = 0.25 / lum;
    let dlogg_dlnr = -2.0 / LN10;
    // T and Pgas in (L, ln R).
    let dt_dlnteff = v.dt_dteff * teff;
    let dt_dl = dt_dlnteff * dlnteff_dl;
    let dt_dlnr = v.dt_dlogg * dlogg_dlnr + dt_dlnteff * dlnteff_dlnr;
    let dpgas_dlnteff = v.dpgas_dteff * teff;
    let dpgas_dl = dpgas_dlnteff * dlnteff_dl;
    let dpgas_dlnr = v.dpgas_dlogg * dlogg_dlnr + dpgas_dlnteff * dlnteff_dlnr;
    let dprad_dt = 4.0 * prad / v.t;
    Ok(AtmPoint {
        lum,
        ln_r,
        ln_t: [ln_t, dt_dl / v.t, dt_dlnr / v.t],
        ln_p: [
            ln_p,
            (dpgas_dl + dprad_dt * dt_dl) / p,
            (dpgas_dlnr + dprad_dt * dt_dlnr) / p,
        ],
    })
}

/// A table boundary evaluated at one surface state: the blend weight
/// `alfa` of the `T_tau` part with its partials in `L` and `ln R`, the
/// table part when `beta > 0`, and the optical depth of the `T_tau` part
/// (`s% tau_base`: the table's base when `beta > 0`, the relation's when
/// the state is wholly off the table, `get_table`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TableEval {
    /// The surface luminosity it was evaluated at (erg s^-1).
    pub lum: f64,
    /// The surface `ln r` it was evaluated at.
    pub ln_r: f64,
    /// `alfa` and its partials in `L` and `ln R`.
    pub alfa: [f64; 3],
    /// The table part, when `beta > 0`.
    pub table: Option<AtmPoint>,
    /// The optical depth at which the `T_tau` part is evaluated.
    pub tau_off: f64,
}

impl TableEval {
    /// `alfa` at surface luminosity `lum` and `ln r = ln_r`, to first
    /// order about the point.
    pub(crate) fn alfa_at<R: Real>(&self, lum: R, ln_r: R) -> R {
        let c = R::cst;
        c(self.alfa[0])
            + c(self.alfa[1]) * (lum - c(self.lum))
            + c(self.alfa[2]) * (ln_r - c(self.ln_r))
    }
}

/// The table boundary at surface luminosity `lum`, `ln r = ln_r`, mass
/// `m` and outer-cell metallicity `z` (everything but the `T_tau` part).
///
/// # Errors
/// As [`table_point`] (the table is not evaluated when `beta = 0`), the
/// provider's grid error, [`TableFailure::OffTable`] when `alfa > 0`
/// without an off-table atmosphere ([`TableAtm::off_table_t_tau`]), and
/// [`TableFailure::TauBaseChange`] wholly off a table whose `tau_base`
/// differs from the off-table relation's.
pub fn table_eval(
    source: &dyn AtmTableSource,
    s: &TableAtm,
    z: f64,
    lum: f64,
    ln_r: f64,
    m: f64,
) -> Result<TableEval, SurfaceError> {
    let r = Exact::exp(ln_r);
    if !(lum > 0.0 && r > 0.0 && m > 0.0) {
        return Err(SurfaceError::NonPositive);
    }
    let teff = teff_of(lum, r);
    let logs = (teff, Exact::log10(teff), Exact::log10(G * m / (r * r)));
    table_eval_at(source, s, z, lum, ln_r, logs)
}

/// [`table_eval`] at a given `Teff` (K), `log10 Teff` and `log10 g`, as
/// the surface state forms them (`lum`, `ln_r` positive and consistent
/// with them): the blend and the table part both read these.
///
/// # Errors
/// As [`table_eval`].
pub fn table_eval_at(
    source: &dyn AtmTableSource,
    s: &TableAtm,
    z: f64,
    lum: f64,
    ln_r: f64,
    (teff, logteff, logg): (f64, f64, f64),
) -> Result<TableEval, SurfaceError> {
    let w = blend(source.grid(s.table)?, logteff, logg);
    // log10 Teff = (ln L / 4 - ln R / 2 + const) / ln 10 for L > 1.
    let dlogteff_dl = if lum > 1.0 { 0.25 / (lum * LN10) } else { 0.0 };
    let dlogteff_dlnr = -0.5 / LN10;
    let dlogg_dlnr = -2.0 / LN10;
    let alfa = [
        w.alfa,
        w.dalfa_dlogteff * dlogteff_dl,
        w.dalfa_dlogteff * dlogteff_dlnr + w.dalfa_dlogg * dlogg_dlnr,
    ];
    if w.alfa != 0.0 && !s.off_table_t_tau {
        return Err(AtmTableError {
            table: s.table,
            failure: TableFailure::OffTable,
        }
        .into());
    }
    // MESA's exact test `s% tau_base /= tau_base`
    // (`star/private/atm_support.f90:548`).
    #[allow(clippy::float_cmp)]
    if w.beta == 0.0 && s.table.tau_base() != s.off_table.relation.tau_base() {
        return Err(AtmTableError {
            table: s.table,
            failure: TableFailure::TauBaseChange,
        }
        .into());
    }
    let table = if w.beta == 0.0 {
        None
    } else {
        Some(table_point_at(source, s.table, z, lum, ln_r, (teff, logg))?)
    };
    let tau_off = if w.beta == 0.0 {
        s.off_table.relation.tau_base()
    } else {
        s.table.tau_base()
    };
    Ok(TableEval {
        lum,
        ln_r,
        alfa,
        table,
        tau_off,
    })
}

/// `(ln T, ln P)` at the surface face under a table boundary: the blend
/// `alfa (ln T, ln P)_T_tau + beta (ln T, ln P)_table` (`get_table`), with
/// `alfa` and the table part from `eval` to first order about its point,
/// and the `T_tau` part at `eval.tau_off` in the row under `'fixed'`
/// opacity (`kap` the outer cell's) or from `off` otherwise. `lum` and
/// `r` are the surface face's (`ln_r` with `r`), `m` the star's mass.
///
/// # Errors
///
/// As [`crate::surface::t_tau_fixed`], and
/// [`SurfaceError::Unavailable`] when an opacity choice other than
/// `'fixed'` comes without `off`.
pub fn table_surface<R: Real>(
    s: &TableAtm,
    eval: &TableEval,
    off: Option<&AtmPoint>,
    kap: R,
    lum: R,
    (ln_r, r): (R, R),
    m: f64,
) -> Result<(R, R), SurfaceError> {
    let c = R::cst;
    let alfa = eval.alfa_at(lum, ln_r);
    let (mut ln_t, mut ln_p) = (c(0.0), c(0.0));
    if eval.alfa[0] != 0.0 {
        let (t, p) = t_tau_surface(
            &s.off_table,
            eval.tau_off,
            kap,
            lum,
            (ln_r, r),
            m,
            off,
        )?;
        ln_t = alfa * t;
        ln_p = alfa * p;
    }
    if let Some(tab) = &eval.table {
        let beta = c(1.0) - alfa;
        let (t, p) = tab.at(lum, ln_r);
        ln_t = ln_t + beta * t;
        ln_p = ln_p + beta * p;
    }
    Ok((ln_t, ln_p))
}

/// The outer cell's two residual rows under a table boundary:
/// [`table_surface`], then the half-cell offsets as under `T_tau`
/// ([`crate::surface::boundary_rows`]). `ln_p`, `ln_t`, `kap` and
/// `grad_t` are the outer cell's and its face's, as there.
///
/// # Errors
///
/// As [`table_surface`] and [`crate::surface::boundary_rows`].
#[allow(clippy::too_many_arguments)]
pub fn table_rows<R: Real>(
    s: &TableAtm,
    eval: &TableEval,
    off: Option<&AtmPoint>,
    (ln_p, ln_t, kap, grad_t): (R, R, R, R),
    lum: R,
    (ln_r, r): (R, R),
    m: f64,
    dm: f64,
) -> Result<(R, R), SurfaceError> {
    let surf = table_surface(s, eval, off, kap, lum, (ln_r, r), m)?;
    surface_residuals(ln_p, ln_t, grad_t, surf, r, m, dm)
}

/// MESA's metallicity of a zone, `max(0, min(1, 1 - (X + Y)))` with `X`
/// and `Y` summed over the species of charge 1 and 2
/// (`basic_composition_info` in `chem/public/chem_lib.f90`), from mass
/// fractions `xa` and charge numbers `charge`.
#[must_use]
pub fn metallicity(xa: &[f64], charge: &[f64]) -> f64 {
    let (mut xh, mut xhe) = (0.0, 0.0);
    // Charges are whole numbers.
    for (x, &z) in xa.iter().zip(charge) {
        if (z - 1.0).abs() < 0.5 {
            xh += x;
        } else if (z - 2.0).abs() < 0.5 {
            xhe += x;
        }
    }
    (1.0 - (xh + xhe)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::{blend, AtmTableName, TableGrid};

    fn grid() -> TableGrid {
        TableGrid {
            logg: vec![-0.5, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.5],
            teff_min: 2000.0,
            teff_bound: vec![10_000.0; 8],
        }
    }

    #[test]
    fn the_table_names_and_bases_are_mesas() {
        for n in [
            "photosphere",
            "tau_100",
            "tau_10",
            "tau_1",
            "tau_1m1",
            "WD_tau_25",
            "DB_WD_tau_25",
        ] {
            let t = AtmTableName::from_mesa(n).expect(n);
            assert_eq!(t.mesa_name(), n);
        }
        assert_eq!(AtmTableName::from_mesa("bogus"), None);
        assert_eq!(AtmTableName::WdTau25.tau_base(), 25.1188);
    }

    #[test]
    fn inside_the_grid_the_table_alone_and_outside_the_t_tau_atmosphere_alone()
    {
        let g = grid();
        let b = blend(&g, 3.7, 4.4);
        assert_eq!((b.alfa, b.beta), (0.0, 1.0));
        for (lt, lg) in [(4.5, 4.4), (3.7, 6.0), (3.7, -1.0), (3.2, 4.4)] {
            let b = blend(&g, lt, lg);
            assert_eq!((b.alfa, b.beta), (1.0, 0.0), "{lt} {lg}");
        }
    }

    #[test]
    fn the_blend_weight_partials_match_finite_differences_in_every_margin() {
        let g = grid();
        let h = 1e-7;
        // Hot edge, high- and low-gravity edges, and two corners.
        for (lt, lg) in [
            (3.996, 4.4),
            (3.7, 5.496),
            (3.7, -0.2),
            (3.996, 5.496),
            (3.995, -0.3),
        ] {
            let b = blend(&g, lt, lg);
            assert!(b.alfa > 0.0 && b.alfa < 1.0, "{lt} {lg}: {b:?}");
            let fd_t = (blend(&g, lt + h, lg).alfa
                - blend(&g, lt - h, lg).alfa)
                / (2.0 * h);
            let fd_g = (blend(&g, lt, lg + h).alfa
                - blend(&g, lt, lg - h).alfa)
                / (2.0 * h);
            assert!(
                (b.dalfa_dlogteff - fd_t).abs() < 1e-6 * fd_t.abs().max(1.0)
            );
            assert!((b.dalfa_dlogg - fd_g).abs() < 1e-6 * fd_g.abs().max(1.0));
        }
    }
}
