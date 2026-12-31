// SPDX-License-Identifier: GPL-3.0-or-later
//! The outer boundary of the structure: MESA's `T_tau` atmosphere at the
//! surface face, with the half-cell offsets to the centre of the outer cell
//! (`#2225`, `atm_option = 'T_tau'`).
//!
//! MESA evaluates the surface pressure and temperature at
//! `tau_surf = tau_factor * tau_base` on the outer face of cell 1
//! (`star/private/hydro_vars.f90:829`) and sets the outer cell to
//! `P_bc = P_surf + G m dm_1 / (8 pi r^4)` and
//! `T_bc = T_surf + dP0 gradT_1 T_1 / P_1`
//! (`star/private/hydro_eqns.f90:857-865`), with residuals
//! `(ln P_bc - ln P_1) / max(1, ln P_1)` and the same for `T`
//! (`hydro_eqns.f90`, `set_Psurf_BC` and `set_Tsurf_BC`). With
//! `atm_T_tau_opacity = 'fixed'` the atmosphere takes the outer cell's
//! current opacity (`star/private/atm_support.f90:283-284`,
//! `s% opacity(1)`, which the solver re-evaluates at every iterate:
//! `skip_kap = .false.` in `set_vars_for_solver`,
//! `star/private/solver_support.f90:826`), so the boundary depends on the
//! cell's density and temperature through it; the rows here are generic
//! in the dual type and carry those partials exactly.
//!
//! With `tau_factor >= 1` the photosphere is the surface face
//! (`star/private/star_utils.f90:1149-1157`) and `Teff` is the black-body
//! temperature of the face's `L` (at least 1 erg s^-1) and `r`. Below 1 the
//! photosphere lies inside the model, at `tau_base`
//! ([`crate::photosphere`]), and `Teff` takes its radius
//! ([`t_tau_fixed_at`]).

use spyres_next_num::{MathPolicy, Real};

use crate::consts::{C_LIGHT, FOUR_PI, G, LN10, PI, SIGMA_SB};

/// MESA's `T(tau)` relations (`atm/private/atm_t_tau_relations.f90`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TTauRelation {
    /// `q(tau) = 2/3`.
    Eddington,
    /// Solar Hopf function (Sonoi et al. 2019).
    SolarHopf,
    /// Krishna Swamy (1966).
    KrishnaSwamy,
    /// Ball (2021) fit to Trampedach et al. (2014).
    TrampedachSolar,
}

impl TTauRelation {
    /// The relation named by MESA's `atm_T_tau_relation`, if one of the four.
    #[must_use]
    pub fn from_mesa(name: &str) -> Option<Self> {
        match name {
            "Eddington" => Some(Self::Eddington),
            "solar_Hopf" => Some(Self::SolarHopf),
            "Krishna_Swamy" => Some(Self::KrishnaSwamy),
            "Trampedach_solar" => Some(Self::TrampedachSolar),
            _ => None,
        }
    }

    /// MESA's name of the relation.
    #[must_use]
    pub const fn mesa_name(self) -> &'static str {
        match self {
            Self::Eddington => "Eddington",
            Self::SolarHopf => "solar_Hopf",
            Self::KrishnaSwamy => "Krishna_Swamy",
            Self::TrampedachSolar => "Trampedach_solar",
        }
    }

    /// `tau_base`, where `T = Teff` (`get_T_tau_base`,
    /// `atm_t_tau_relations.f90`).
    #[must_use]
    pub const fn tau_base(self) -> f64 {
        match self {
            Self::Eddington => 2.0 / 3.0,
            Self::SolarHopf => 0.411_643_350_2,
            Self::KrishnaSwamy => 0.312_156_3,
            Self::TrampedachSolar => 0.514_792_905_805_714_7,
        }
    }

    /// `ln T` at optical depth `tau` for effective temperature `teff` (K):
    /// `T^4 = 3/4 Teff^4 (tau + q(tau))` (`eval_T_tau`).
    #[must_use]
    pub fn ln_t<R: Real>(self, tau: f64, teff: R) -> R {
        let c = R::cst;
        let teff4 = teff * teff * teff * teff;
        let neg_exp = |q: f64| c(-(tau * q)).exp();
        let tq = match self {
            Self::Eddington => c(tau + 2.0 / 3.0),
            Self::SolarHopf => {
                c(tau + 1.0361)
                    + c(-0.3134) * neg_exp(2.447_999_95)
                    + c(-0.295_899_99) * neg_exp(30.0)
            }
            Self::KrishnaSwamy => {
                c(tau + 1.39)
                    + c(-0.815) * neg_exp(2.54)
                    + c(-0.025) * neg_exp(30.0)
            }
            Self::TrampedachSolar => {
                const C0: f64 = 0.688_730_200_592_965_6;
                const C1: f64 = 0.066_869_786_083_344_9;
                const A: f64 = 0.926_212_649_769_125;
                const V: f64 = 0.765_785_689_340_246_6;
                const B: f64 = 0.114_874_290_276_943_3;
                let x = c(tau).ln() / c(LN10);
                c(tau + C0)
                    + c(C1) * (x - c(B))
                    + c(V) * ((x - c(A)) / c(V)).exp()
            }
        };
        c(0.25) * (tq * (c(0.75) * teff4)).ln()
    }

    /// `q'(tau)`, the derivative of the relation's Hopf function
    /// (`eval_T_tau_dq_dtau`, `atm/private/atm_t_tau_relations.f90:233-365`),
    /// which MESA's `use_T_tau_gradr_factor` adds to 1 on the radiative
    /// gradient of each face (`star/private/hydro_vars.f90:586-597`).
    #[must_use]
    pub fn dq_dtau<P: MathPolicy>(self, tau: f64) -> f64 {
        match self {
            Self::Eddington => 0.0,
            Self::SolarHopf => {
                const Q2: f64 = -0.3134;
                const Q3: f64 = 2.447_999_95;
                const Q4: f64 = -0.295_899_99;
                const Q5: f64 = 30.0;
                let e1 = P::exp(-Q3 * tau);
                let e2 = P::exp(-Q5 * tau);
                -Q2 * Q3 * e1 - Q4 * Q5 * e2
            }
            Self::KrishnaSwamy => {
                const Q2: f64 = -0.815;
                const Q3: f64 = 2.54;
                const Q4: f64 = -0.025;
                const Q5: f64 = 30.0;
                let e1 = P::exp(-Q3 * tau);
                let e2 = P::exp(-Q5 * tau);
                -Q2 * Q3 * e1 - Q4 * Q5 * e2
            }
            Self::TrampedachSolar => {
                const C1: f64 = 0.066_869_786_083_344_9;
                const A: f64 = 0.926_212_649_769_125;
                const V: f64 = 0.765_785_689_340_246_6;
                const B: f64 = 0.114_874_290_276_943_3;
                const W: f64 = 0.051_499_904_716_986_9;
                // MESA's literal `iln10` (`const/public/const_def.f90:55`).
                const ILN10: f64 = 0.434_294_481_903_251_87;
                let x = P::log10(tau);
                (C1 + P::exp((x - A) / V)) / (1.0 + P::exp((x - B) / W)) / tau
                    * ILN10
            }
        }
    }
}

/// MESA's `atm_T_tau_opacity`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TTauOpacity {
    /// The outer cell's current opacity (`'fixed'`).
    Fixed,
    /// A uniform opacity iterated to the opacity at the surface point
    /// (`'iterated'`), from the outer cell's opacity at the start of the
    /// step, to `errtol` within `max_iters` iterations
    /// (`atm_T_tau_errtol`, `atm_T_tau_max_iters`;
    /// `star/private/atm_support.f90:293-317`,
    /// [`crate::surface_solve::iterated`]).
    Iterated {
        /// The tolerance solved to ([`Self::iterated`]).
        errtol: f64,
        /// `atm_T_tau_max_iters`.
        max_iters: u32,
    },
    /// The opacity varying through the atmosphere: hydrostatic
    /// equilibrium integrated inward from `tau_surf / 1e5` to `tau_surf`
    /// to `errtol` in at most `max_steps` steps (`'varying'`;
    /// `atm_T_tau_errtol`, `atm_T_tau_max_steps`;
    /// `atm/private/atm_t_tau_varying.f90`,
    /// [`crate::surface_solve::varying`]).
    Varying {
        /// `atm_T_tau_errtol`.
        errtol: f64,
        /// `atm_T_tau_max_steps`.
        max_steps: u32,
    },
}

/// Loosest opacity tolerance the `'iterated'` atmosphere is solved to
/// (dimensionless, MESA's `|d kap| / (1 + kap)`).
///
/// Departure from MESA (`#2205`, proposed): MESA stops at
/// `atm_T_tau_errtol` (default `1e-7`; `atm/private/
/// atm_t_tau_uniform.f90`). The number of rounds then changes with the
/// surface state, `P_surf` jumps by about the tolerance where it does, and
/// a Newton solve that asks for smaller corrections cycles between the two
/// sides of the jump at every step size. A tighter setting is kept.
pub const ITERATED_ERRTOL_MAX: f64 = 1e-10;

impl TTauOpacity {
    /// The `'iterated'` choice solved to the tighter of `errtol`
    /// (`atm_T_tau_errtol`) and [`ITERATED_ERRTOL_MAX`].
    #[must_use]
    pub const fn iterated(errtol: f64, max_iters: u32) -> Self {
        Self::Iterated {
            errtol: errtol.min(ITERATED_ERRTOL_MAX),
            max_iters,
        }
    }

    /// MESA's name of the choice (without its parameters).
    #[must_use]
    pub const fn mesa_name(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Iterated { .. } => "iterated",
            Self::Varying { .. } => "varying",
        }
    }

    /// MESA's name of the choice, with its parameters.
    #[must_use]
    pub fn describe(self) -> String {
        match self {
            Self::Fixed => "fixed".to_owned(),
            Self::Iterated { errtol, max_iters } => {
                format!("iterated (errtol {errtol:e}, max_iters {max_iters})")
            }
            Self::Varying { errtol, max_steps } => {
                format!("varying (errtol {errtol:e}, max_steps {max_steps})")
            }
        }
    }
}

/// The `T_tau` boundary's settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TTau {
    /// `atm_T_tau_relation`.
    pub relation: TTauRelation,
    /// `atm_T_tau_opacity`.
    pub opacity: TTauOpacity,
    /// MESA's `s% tau_base`: the base optical depth of the run's relation,
    /// set once at the start of the run (`get_atm_tau_base`,
    /// `star/job/run_star_support.f90:1546`) and kept when a hook changes
    /// the relation, so that `tau_surf` and the photosphere's optical depth
    /// stay those of the starting relation.
    pub tau_base: f64,
    /// MESA's `Pextra_factor` (default 1): the extra surface pressure
    /// `Pextra_factor (kap / tau) (L / M) / (6 pi c G)` as a fraction of
    /// `tau g / kap` (`atm/private/atm_t_tau_uniform.f90`, `eval_data`).
    pub pextra_factor: f64,
    /// MESA's `tau_factor` (default 1): the optical depth of the surface
    /// face is `tau_factor * tau_base` (`hydro_vars.f90:829`). Below 1 the
    /// photosphere lies inside the model ([`crate::photosphere`]).
    pub tau_factor: f64,
    /// MESA's `mlt_make_surface_no_mixing`: the surface face is radiative,
    /// so its `gradT` is `gradr`.
    pub surface_no_mixing: bool,
}

impl TTau {
    /// The optical depth of the surface face, `tau_factor * tau_base` in
    /// MESA's order (`hydro_vars.f90:829`).
    #[must_use]
    pub fn tau_surf(&self) -> f64 {
        self.tau_factor * self.tau_base
    }
}

/// The outer boundary of the structure.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Surface {
    /// This crate's grey Eddington condition at the centre of the outer
    /// cell ([`crate::atm::grey`]); the default for runs without a case.
    #[default]
    Grey,
    /// MESA's `T_tau` atmosphere at the surface face.
    TTau(TTau),
    /// MESA's model-atmosphere table at the surface face, blended with the
    /// `T_tau` atmosphere off the table ([`crate::surface_table`]).
    Table(crate::surface_table::TableAtm),
    /// MESA's irradiated grey atmosphere at the surface face
    /// ([`crate::surface_irradiated`]).
    Irradiated(crate::surface_irradiated::Irradiated),
    /// Fixed constant `(ln P, ln T)` outer boundary with zero partials
    /// (`use_other_surface_PT`, e.g. `constant_surface_PT`).
    ConstantPt {
        /// Fixed `ln(P_surf / dyn cm^-2)`.
        ln_p: f64,
        /// Fixed `ln(T_surf / K)`.
        ln_t: f64,
    },
}

impl Surface {
    /// MESA's `atm_option` name (lower-case for receipt matching).
    #[must_use]
    pub const fn mesa_option(self) -> &'static str {
        match self {
            Self::Grey => "grey",
            Self::TTau(_) => "t_tau",
            Self::Table(_) => "table",
            Self::Irradiated(_) => "irradiated_grey",
            Self::ConstantPt { .. } => "other",
        }
    }

    /// The `T_tau` settings: the boundary's, or the off-table atmosphere's
    /// under a table; `None` for the grey boundary.
    #[must_use]
    pub const fn t_tau(&self) -> Option<&TTau> {
        match self {
            Self::Grey | Self::ConstantPt { .. } => None,
            Self::TTau(t) => Some(t),
            Self::Table(t) => Some(&t.off_table),
            Self::Irradiated(t) => Some(&t.base),
        }
    }

    /// One line for the run record.
    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::Grey => "grey".to_owned(),
            Self::Irradiated(t) => t.describe(),
            Self::ConstantPt { ln_p, ln_t } => {
                format!("constant_PT lnP={ln_p} lnT={ln_t}")
            }
            Self::Table(t) => format!(
                "table {} off-table {}{}",
                t.table.mesa_name(),
                if t.off_table_t_tau { "" } else { "none, " },
                Self::TTau(t.off_table).describe()
            ),
            Self::TTau(t) => format!(
                "T_tau {} {} Pextra_factor {} tau_factor {}{}",
                t.relation.mesa_name(),
                t.opacity.describe(),
                t.pextra_factor,
                t.tau_factor,
                if t.surface_no_mixing {
                    " surface_no_mixing"
                } else {
                    ""
                }
            ),
        }
    }
}

/// Why the atmosphere cannot serve a surface state; the step is retried
/// shorter, as MESA's `ierr` from `get_surf_PT` fails the solver
/// iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceError {
    /// `L`, `R` or `M` not positive (`eval_T_tau_uniform`; `L_surf < 0`
    /// in `get_surf_PT`).
    NonPositive,
    /// A non-finite `ln P`, `ln T` or boundary value (`is_bad` in
    /// `eval_data` and `PT_eqns_surf`).
    NonFinite,
    /// The EOS or the opacity failed at a point of the atmosphere
    /// (`eos_proc`, `kap_proc`; a non-positive opacity included).
    Microphysics,
    /// The opacity iteration or the integration did not finish within
    /// its limit (`max_iters`, `max_steps`).
    NotConverged,
    /// The structure has no atmosphere solve for this choice of opacity
    /// (a setup error).
    Unavailable,
    /// A model-atmosphere table failed, named in the error
    /// ([`crate::surface_table`]).
    Table(crate::surface_table::AtmTableError),
}

impl From<crate::surface_table::AtmTableError> for SurfaceError {
    fn from(e: crate::surface_table::AtmTableError) -> Self {
        Self::Table(e)
    }
}

/// An atmosphere evaluated at one surface state, with its partials in the
/// surface luminosity and radius: the result of an opacity choice that
/// needs the microphysics ([`crate::surface_solve`]). Under `'iterated'`
/// the implicit dependence of the opacity on `L` and `R` is folded into
/// the partials and the outer cell's opacity no longer enters
/// (`atm/private/atm_t_tau_uniform.f90`, the fix-up after the
/// iteration); under `'varying'` the partials are central differences in
/// `ln Teff`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtmPoint {
    /// The surface luminosity it was evaluated at (erg s^-1).
    pub lum: f64,
    /// The surface `ln r` it was evaluated at.
    pub ln_r: f64,
    /// `ln T_surf` and its partials in `L` and `ln R`.
    pub ln_t: [f64; 3],
    /// `ln P_surf` and its partials in `L` and `ln R`.
    pub ln_p: [f64; 3],
}

impl AtmPoint {
    /// `ln T_surf` and `ln P_surf` at surface luminosity `lum` and
    /// `ln r = ln_r` to first order about the point: exact at the point,
    /// with its partials.
    pub(crate) fn at<R: Real>(&self, lum: R, ln_r: R) -> (R, R) {
        let c = R::cst;
        let (dl, dr) = (lum - c(self.lum), ln_r - c(self.ln_r));
        let lin = |v: [f64; 3]| c(v[0]) + c(v[1]) * dl + c(v[2]) * dr;
        (lin(self.ln_t), lin(self.ln_p))
    }
}

/// Surface values at `tau_surf`.
#[derive(Debug, Clone, Copy)]
pub struct SurfacePt<R> {
    /// `ln T_surf`.
    pub ln_t: R,
    /// `ln P_surf` (total pressure).
    pub ln_p: R,
    /// `Teff` (K).
    pub teff: R,
}

/// MESA's `T_tau` atmosphere with `'fixed'` opacity
/// (`atm_eval_T_tau_uniform` with `max_iters = 0`,
/// `atm/private/atm_t_tau_uniform.f90`) at optical depth `tau_surf` for
/// the surface luminosity `lum` (erg s^-1), radius `r` (cm), mass `m` (g)
/// and opacity `kap` (cm^2 g^-1).
///
/// # Errors
///
/// [`SurfaceError::NonPositive`] when `lum`, `r` or `m` is not positive,
/// [`SurfaceError::NonFinite`] when `ln P` or `ln T` is not finite.
pub fn t_tau_fixed<R: Real>(
    s: &TTau,
    tau_surf: f64,
    lum: R,
    r: R,
    m: f64,
    kap: R,
) -> Result<SurfacePt<R>, SurfaceError> {
    t_tau_fixed_at(s, tau_surf, lum, r, m, kap, 1.0)
}

/// [`t_tau_fixed`] with the photosphere at `phot` times the surface radius
/// (`r_phot / r(1)`, 1 when the photosphere is the surface face): `Teff`
/// is the black-body temperature of `max(1, L)` at `phot r` (MESA's
/// `s% Teff` from `set_phot_info`, `star_utils.f90:1094-1106`, with the
/// photosphere of `get_phot_info`, [`crate::photosphere`]), its partial in
/// `ln R` still `-1/2` as MESA's (`atm/private/atm_t_tau_uniform.f90`,
/// `eval_data`, which takes `Teff` as given).
///
/// # Errors
///
/// As [`t_tau_fixed`].
pub fn t_tau_fixed_at<R: Real>(
    s: &TTau,
    tau_surf: f64,
    lum: R,
    r: R,
    m: f64,
    kap: R,
    phot: f64,
) -> Result<SurfacePt<R>, SurfaceError> {
    t_tau_fixed_cgrav(s, tau_surf, lum, r, (m, G), kap, phot)
}

/// [`t_tau_fixed_at`] with the gravitational constant `cgrav` of the
/// surface face (cm^3 g^-1 s^-2; MESA's `cgrav(1)`, which `get_atm_PT`
/// and `Pextra` read, `hydro_vars.f90:963, 994`, [`crate::cgrav`]) in
/// place of [`G`].
///
/// # Errors
///
/// As [`t_tau_fixed_at`].
pub fn t_tau_fixed_cgrav<R: Real>(
    s: &TTau,
    tau_surf: f64,
    lum: R,
    r: R,
    (m, cgrav): (f64, f64),
    kap: R,
    phot: f64,
) -> Result<SurfacePt<R>, SurfaceError> {
    let c = R::cst;
    // `eval_T_tau_uniform` refuses L, R or M <= 0; a NaN fails too.
    if !(lum.val() > 0.0 && r.val() > 0.0 && m > 0.0) {
        return Err(SurfaceError::NonPositive);
    }
    // `set_phot_info`: the black-body temperature of max(1, L(1)) and r(1)
    // (`atm_black_body_T`); MESA's partials take `d ln Teff / dL = 1/(4L)`.
    let l_phot = if lum.val() < 1.0 { c(1.0) } else { lum };
    let r_phot = r * c(phot);
    let teff = (c(0.25)
        * (l_phot / (c(FOUR_PI * SIGMA_SB) * r_phot * r_phot)).ln())
    .exp();
    let g = c(cgrav * m) / (r * r);
    let p0 = c(tau_surf) * g / kap;
    let pextra = c(s.pextra_factor) * (kap / c(tau_surf)) * (lum / c(m))
        / c(6.0 * PI * C_LIGHT * cgrav);
    let p = p0 * (c(1.0) + pextra);
    let ln_p = p.ln();
    let ln_t = s.relation.ln_t(tau_surf, teff);
    if !(ln_p.val().is_finite() && ln_t.val().is_finite()) {
        return Err(SurfaceError::NonFinite);
    }
    Ok(SurfacePt { ln_t, ln_p, teff })
}

/// The two boundary residuals of the outer cell (pressure, temperature) in
/// MESA's form (`PT_eqns_surf`, `star/private/hydro_eqns.f90`): the
/// atmosphere at `tau_surf = tau_base` on the surface face, offset to the
/// cell centre by `dP0 = G m dm_1 / (8 pi r^4)` and
/// `dT0 = dP0 gradT_1 T_1 / P_1`. `ln_p` and `ln_t` are the cell's, `kap`
/// its opacity, `grad_t` the surface face's `gradT`, `lum` and `r` the
/// face's (`ln_r` with `r`), `m` the star's mass and `dm` the cell's (g).
/// `atm` is the atmosphere at this surface state for the opacity choices
/// that need the microphysics (unused under `'fixed'`).
///
/// # Errors
///
/// As [`t_tau_fixed`], [`SurfaceError::Unavailable`] when an opacity
/// choice other than `'fixed'` comes without `atm`, and
/// [`SurfaceError::NonFinite`] for a non-finite boundary value.
#[allow(clippy::too_many_arguments)]
pub fn boundary_rows<R: Real>(
    s: &TTau,
    ln_p: R,
    ln_t: R,
    kap: R,
    grad_t: R,
    lum: R,
    (ln_r, r): (R, R),
    m: f64,
    dm: f64,
    atm: Option<&AtmPoint>,
) -> Result<(R, R), SurfaceError> {
    boundary_rows_at(
        s,
        (ln_p, ln_t, kap, grad_t),
        lum,
        (ln_r, r),
        (m, dm),
        atm,
        1.0,
    )
}

/// [`boundary_rows`] with the photosphere at `phot` times the surface
/// radius ([`t_tau_fixed_at`]); `(ln_p, ln_t, kap, grad_t)` and `(m, dm)`
/// as there.
///
/// # Errors
///
/// As [`boundary_rows`], and [`SurfaceError::Unavailable`] for a
/// photosphere inside the model under an opacity choice other than
/// `'fixed'`.
pub fn boundary_rows_at<R: Real>(
    s: &TTau,
    (ln_p, ln_t, kap, grad_t): (R, R, R, R),
    lum: R,
    (ln_r, r): (R, R),
    (m, dm): (f64, f64),
    atm: Option<&AtmPoint>,
    phot: f64,
) -> Result<(R, R), SurfaceError> {
    boundary_rows_cgrav(
        s,
        (ln_p, ln_t, kap, grad_t),
        lum,
        (ln_r, r),
        (m, dm, G),
        atm,
        phot,
    )
}

/// [`boundary_rows_at`] with the gravitational constant `cgrav` of the
/// surface face (cm^3 g^-1 s^-2; MESA's `cgrav(1)`, [`crate::cgrav`]) in
/// the atmosphere under `'fixed'` opacity ([`t_tau_fixed_cgrav`]) and in
/// the half-cell offset (`hydro_eqns.f90:860`). The tabulated atmospheres
/// behind `atm` are formed with [`G`].
///
/// # Errors
///
/// As [`boundary_rows_at`].
pub fn boundary_rows_cgrav<R: Real>(
    s: &TTau,
    (ln_p, ln_t, kap, grad_t): (R, R, R, R),
    lum: R,
    (ln_r, r): (R, R),
    (m, dm, cgrav): (f64, f64, f64),
    atm: Option<&AtmPoint>,
    phot: f64,
) -> Result<(R, R), SurfaceError> {
    // The other opacity choices take the photosphere in `atm`, formed at
    // it ([`crate::surface_solve`]).
    #[allow(clippy::float_cmp)]
    let surf = if phot != 1.0 && s.opacity == TTauOpacity::Fixed {
        let pt =
            t_tau_fixed_cgrav(s, s.tau_surf(), lum, r, (m, cgrav), kap, phot)?;
        (pt.ln_t, pt.ln_p)
    } else {
        t_tau_surface(s, s.tau_surf(), kap, lum, (ln_r, r), (m, cgrav), atm)?
    };
    surface_residuals(ln_p, ln_t, grad_t, surf, r, (m, cgrav), dm)
}

/// `(ln T, ln P)` of the `T_tau` atmosphere at optical depth `tau`: in the
/// row under `'fixed'`, from `atm` otherwise.
pub(crate) fn t_tau_surface<R: Real>(
    s: &TTau,
    tau: f64,
    kap: R,
    lum: R,
    (ln_r, r): (R, R),
    (m, cgrav): (f64, f64),
    atm: Option<&AtmPoint>,
) -> Result<(R, R), SurfaceError> {
    match (s.opacity, atm) {
        (TTauOpacity::Fixed, _) => {
            let pt = t_tau_fixed_cgrav(s, tau, lum, r, (m, cgrav), kap, 1.0)?;
            Ok((pt.ln_t, pt.ln_p))
        }
        (_, Some(a)) => Ok(a.at(lum, ln_r)),
        (_, None) => Err(SurfaceError::Unavailable),
    }
}

/// The two residual rows of the outer cell from the atmosphere's
/// `(ln T, ln P)` at the surface face, `surf` (see [`boundary_rows`]).
pub(crate) fn surface_residuals<R: Real>(
    ln_p: R,
    ln_t: R,
    grad_t: R,
    (temperature_surf, pressure_surf): (R, R),
    r: R,
    (m, cgrav): (f64, f64),
    dm: f64,
) -> Result<(R, R), SurfaceError> {
    let c = R::cst;
    let r2 = r * r;
    let dp0 = c(cgrav * m * dm / (8.0 * PI)) / (r2 * r2);
    let dt0 = dp0 * grad_t * ln_t.exp() / ln_p.exp();
    let log_pressure_bc = (pressure_surf.exp() + dp0).ln();
    let log_temperature_bc = (temperature_surf.exp() + dt0).ln();
    if !(log_pressure_bc.val().is_finite()
        && log_temperature_bc.val().is_finite())
    {
        return Err(SurfaceError::NonFinite);
    }
    let scale = |x: R| if x.val() > 1.0 { x } else { c(1.0) };
    Ok((
        (log_pressure_bc - ln_p) / scale(ln_p),
        (log_temperature_bc - ln_t) / scale(ln_t),
    ))
}

/// The boundary pressure (dyn cm^-2) that gives the pressure row `p_res` of
/// [`surface_residuals`] at `ln_p`: the row is
/// `(ln P_bc - ln P) / max(1, ln P)` (`hydro_eqns.f90`, `set_Psurf_BC`).
pub(crate) fn surface_pressure_of_row<R: Real>(ln_p: R, p_res: R) -> R {
    let scale = if ln_p.val() > 1.0 { ln_p } else { R::cst(1.0) };
    (ln_p + p_res * scale).exp()
}

/// Outer-cell residuals for MESA's `use_momentum_outer_BC = .true.`
/// (`hydro_eqns.f90:782-794, 1070-1081`, `hydro_momentum.f90:38-55,
/// 130-150, 480-520`): `offset_P_to_cell_center = .false.` replaces
/// `set_Psurf_BC` with `do_surf_momentum_eqn` using `P_surf` directly,
/// while `offset_T_to_cell_center = .true.` keeps the temperature row
/// identical to [`surface_residuals`].
///
/// Row 0 uses the engine's interior momentum sign convention
/// (`physics::momentum_row_with`): `(P_surf - P_0 + dP0 + accel) / P_0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn surface_residuals_momentum<R: Real>(
    ln_p: R,
    ln_t: R,
    grad_t: R,
    (temperature_surf, pressure_surf): (R, R),
    r: R,
    (m, cgrav): (f64, f64),
    dm: f64,
    accel: Option<R>,
) -> Result<(R, R), SurfaceError> {
    let c = R::cst;
    let r2 = r * r;
    let dp0 = c(cgrav * m * dm / (8.0 * PI)) / (r2 * r2);
    let p = ln_p.exp();
    let p_surf = pressure_surf.exp();
    let num = match accel {
        Some(a) => p_surf - p + dp0 + a,
        None => p_surf - p + dp0,
    };
    let mom = num / p;
    let dt0 = dp0 * grad_t * ln_t.exp() / p;
    let log_temperature_bc = (temperature_surf.exp() + dt0).ln();
    if !(mom.val().is_finite() && log_temperature_bc.val().is_finite()) {
        return Err(SurfaceError::NonFinite);
    }
    let scale = |x: R| if x.val() > 1.0 { x } else { c(1.0) };
    Ok((mom, (log_temperature_bc - ln_t) / scale(ln_t)))
}

/// Outer-cell boundary rows for `T_tau` under `use_momentum_outer_BC`
/// (see [`boundary_rows_at`] and [`surface_residuals_momentum`]).
#[allow(clippy::too_many_arguments)]
pub fn boundary_rows_momentum_at<R: Real>(
    s: &TTau,
    (ln_p, ln_t, kap, grad_t): (R, R, R, R),
    lum: R,
    (ln_r, r): (R, R),
    (m, dm): (f64, f64),
    atm: Option<&AtmPoint>,
    phot: f64,
    accel: Option<R>,
) -> Result<(R, R), SurfaceError> {
    boundary_rows_momentum_cgrav(
        s,
        (ln_p, ln_t, kap, grad_t),
        lum,
        (ln_r, r),
        (m, dm, G),
        atm,
        phot,
        accel,
    )
}

/// [`boundary_rows_momentum_at`] with the gravitational constant `cgrav`
/// of the surface face (cm^3 g^-1 s^-2; MESA's `cgrav(1)`,
/// [`crate::cgrav`]).
#[allow(clippy::too_many_arguments)]
pub fn boundary_rows_momentum_cgrav<R: Real>(
    s: &TTau,
    (ln_p, ln_t, kap, grad_t): (R, R, R, R),
    lum: R,
    (ln_r, r): (R, R),
    (m, dm, cgrav): (f64, f64, f64),
    atm: Option<&AtmPoint>,
    phot: f64,
    accel: Option<R>,
) -> Result<(R, R), SurfaceError> {
    #[allow(clippy::float_cmp)]
    let surf = if phot != 1.0 && s.opacity == TTauOpacity::Fixed {
        let pt =
            t_tau_fixed_cgrav(s, s.tau_surf(), lum, r, (m, cgrav), kap, phot)?;
        (pt.ln_t, pt.ln_p)
    } else {
        t_tau_surface(s, s.tau_surf(), kap, lum, (ln_r, r), (m, cgrav), atm)?
    };
    surface_residuals_momentum(
        ln_p,
        ln_t,
        grad_t,
        surf,
        r,
        (m, cgrav),
        dm,
        accel,
    )
}

#[cfg(test)]
mod tests {
    use super::{
        surface_pressure_of_row, surface_residuals, t_tau_fixed, TTau,
        TTauOpacity, TTauRelation,
    };
    use crate::consts::{C_LIGHT, FOUR_PI, PI, SIGMA_SB};
    use spyres_next_num::{Exact, MathPolicy, Plain, Real};

    type P = Plain<Exact>;
    fn p(x: f64) -> P {
        P::new(x)
    }

    fn fixed(pf: f64) -> TTau {
        TTau {
            relation: TTauRelation::Eddington,
            tau_base: TTauRelation::Eddington.tau_base(),
            opacity: TTauOpacity::Fixed,
            pextra_factor: pf,
            tau_factor: 1.0,
            surface_no_mixing: false,
        }
    }

    #[test]
    fn surface_pressure_of_row_returns_the_atmosphere_pressure() {
        // Without the half-cell offset the row of an atmosphere of ln P = 7
        // must give back that pressure, above and below ln P = 1.
        for ln_p in [9.0_f64, 7.0, 0.5] {
            let (p_res, _) = surface_residuals(
                p(ln_p),
                p(12.0),
                p(0.25),
                (p(12.0), p(7.0)),
                p(1e11),
                (1e35, 6.674_30e-8),
                0.0,
            )
            .expect("finite rows");
            let got = surface_pressure_of_row(p(ln_p), p_res).val();
            let want = Exact::exp(7.0);
            assert!((got / want - 1.0).abs() < 1e-14, "{ln_p}: {got} {want}");
        }
    }

    #[test]
    fn the_iterated_opacity_takes_the_tighter_of_the_setting_and_the_bound() {
        let tol = |set: f64| match TTauOpacity::iterated(set, 50) {
            TTauOpacity::Iterated {
                errtol,
                max_iters: 50,
            } => errtol,
            other => panic!("{other:?}"),
        };
        assert_eq!(tol(1e-7).to_bits(), super::ITERATED_ERRTOL_MAX.to_bits());
        assert_eq!(tol(1e-12).to_bits(), 1e-12_f64.to_bits());
    }

    #[test]
    fn a_relation_changed_during_the_run_keeps_the_starting_tau_base() {
        // MESA sets `s% tau_base` once at the start of the run
        // (`run_star_support.f90:1546`); a hook that later sets
        // `atm_T_tau_relation` leaves it, so `tau_surf` stays.
        let mut t = fixed(1.0);
        t.tau_factor = 0.1;
        let before = t.tau_surf();
        t.relation = TTauRelation::KrishnaSwamy;
        assert_eq!(t.tau_surf().to_bits(), before.to_bits());
        assert_eq!(before, 0.1 * (2.0 / 3.0));
    }

    #[test]
    fn the_eddington_relation_gives_teff_at_tau_two_thirds() {
        let t = TTauRelation::Eddington
            .ln_t(2.0 / 3.0, p(5777.0))
            .exp()
            .val();
        assert!((t / 5777.0 - 1.0).abs() < 1e-12, "{t}");
    }

    /// `q(tau)` of `rel` from [`TTauRelation::ln_t`] at `Teff = 1`.
    fn q(rel: TTauRelation, tau: f64) -> f64 {
        let t4 = (rel.ln_t(tau, p(1.0)) * p(4.0)).exp().val();
        t4 / 0.75 - tau
    }

    #[test]
    fn dq_dtau_is_the_derivative_of_each_relations_q_above_the_photosphere() {
        // Central differences at `h = 1e-6 tau`; the round-off of `q` (~1)
        // is about 1e-16 / h, below 1e-5 of the smallest `|q'|` here.
        // Trampedach's `q'` carries MESA's cut-off `1 / (1 + exp((x - b) /
        // w))`, which is 1 to 1e-26 at these depths.
        for rel in [
            TTauRelation::SolarHopf,
            TTauRelation::KrishnaSwamy,
            TTauRelation::TrampedachSolar,
        ] {
            for tau in [1e-4, 1e-3, 1e-2] {
                let h = 1e-6 * tau;
                let fd = (q(rel, tau + h) - q(rel, tau - h)) / (2.0 * h);
                let d = rel.dq_dtau::<Exact>(tau);
                assert!((d / fd - 1.0).abs() < 1e-5, "{rel:?} {tau} {d} {fd}");
            }
        }
        assert_eq!(TTauRelation::Eddington.dq_dtau::<Exact>(1e-3), 0.0);
    }

    #[test]
    fn trampedachs_dq_dtau_is_mesas_formula_with_its_iln10_literal() {
        let x = Exact::log10(0.5);
        let want = (0.066_869_786_083_344_9
            + Exact::exp(
                (x - 0.926_212_649_769_125) / 0.765_785_689_340_246_6,
            ))
            / (1.0
                + Exact::exp(
                    (x - 0.114_874_290_276_943_3) / 0.051_499_904_716_986_9,
                ))
            / 0.5
            * f64::from_bits(0x3fdb_cb7b_1526_e50f);
        assert_eq!(
            TTauRelation::TrampedachSolar
                .dq_dtau::<Exact>(0.5)
                .to_bits(),
            want.to_bits()
        );
    }

    #[test]
    fn every_relation_gives_teff_at_its_base_to_the_fits_digits() {
        for rel in [
            TTauRelation::SolarHopf,
            TTauRelation::KrishnaSwamy,
            TTauRelation::TrampedachSolar,
        ] {
            let t = rel.ln_t(rel.tau_base(), p(6000.0)).exp().val();
            assert!((t / 6000.0 - 1.0).abs() < 1e-6, "{rel:?} {t}");
        }
    }

    #[test]
    fn pextra_adds_l_over_6_pi_c_r2_and_teff_is_the_black_body_value() {
        let (l, r, m, kap) = (3.828e33, 6.957e10, 1.989e33, 0.3);
        let a =
            t_tau_fixed(&fixed(0.0), 2.0 / 3.0, p(l), p(r), m, p(kap)).unwrap();
        let b =
            t_tau_fixed(&fixed(1.0), 2.0 / 3.0, p(l), p(r), m, p(kap)).unwrap();
        // P(1) - P(0) = (tau g / kap) (kap / tau) L / (6 pi c G M)
        // = L / (6 pi c r^2).
        let extra = l / (6.0 * PI * C_LIGHT * r * r);
        let d = b.ln_p.exp().val() - a.ln_p.exp().val();
        assert!((d / extra - 1.0).abs() < 1e-10, "{d} {extra}");
        let teff4 = l / (FOUR_PI * SIGMA_SB * r * r);
        let t = a.teff.val();
        assert!((t * t * t * t / teff4 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_non_positive_or_nan_luminosity_is_an_error() {
        let s = fixed(1.0);
        assert!(
            t_tau_fixed(&s, 2.0 / 3.0, p(-1.0), p(1e11), 2e33, p(0.3)).is_err()
        );
        assert!(
            t_tau_fixed(&s, 2.0 / 3.0, p(f64::NAN), p(1e11), 2e33, p(0.3))
                .is_err()
        );
    }

    #[test]
    fn momentum_outer_bc_matches_static_root_and_t_row_bit_for_bit() {
        use super::{surface_residuals, surface_residuals_momentum};
        use crate::consts::G;
        let (r, m, dm) = (6.957e11_f64, 1.989e34_f64, 1.0e28_f64);
        let p_surf = 1.2e3_f64;
        let t_surf = 4.2e3_f64;
        let dp0 = G * m * dm / (8.0 * PI * r.powi(4));
        let p0 = p_surf + dp0;
        let (ln_p, ln_t, grad_t) = (p0.ln(), 4.5e3_f64.ln(), 0.25_f64);
        let (r_p_std, r_t_std) = surface_residuals(
            p(ln_p),
            p(ln_t),
            p(grad_t),
            (p(t_surf.ln()), p(p_surf.ln())),
            p(r),
            (m, G),
            dm,
        )
        .expect("std residuals");
        let (r_p_mom, r_t_mom) = surface_residuals_momentum(
            p(ln_p),
            p(ln_t),
            p(grad_t),
            (p(t_surf.ln()), p(p_surf.ln())),
            p(r),
            (m, G),
            dm,
            None,
        )
        .expect("momentum residuals");
        assert!(r_p_std.val().abs() < 1e-14, "{}", r_p_std.val());
        assert!(r_p_mom.val().abs() < 1e-14, "{}", r_p_mom.val());
        assert_eq!(
            r_t_mom.val().to_bits(),
            r_t_std.val().to_bits(),
            "T row must be bit-identical with offset_T_to_cell_center=.true."
        );
    }

    #[test]
    fn momentum_outer_bc_analytic_derivatives_match_closed_form_and_fd() {
        use super::surface_residuals_momentum;
        use crate::consts::G;
        use crate::dual::Dual;

        type D4 = Dual<Exact, 4>;
        // Independent slots: 0=ln_p, 1=ln_p_surf, 2=ln_r, 3=accel
        let (ln_ps, r_val, accel) = (9.8_f64, 6.957e11_f64, 1.5e3_f64);
        let (ln_t, grad_t, m, dm) =
            (8.6_f64, 0.25_f64, 1.989e34_f64, 1.0e26_f64);
        let dp0_init = G * m * dm / (8.0 * PI * r_val.powi(4));
        let ln_p = (ln_ps.exp() + dp0_init + accel).ln();
        let ln_r = r_val.ln();
        let t_surf = D4::new(8.2, [0.0; 4]);
        let (r0, _) = surface_residuals_momentum(
            D4::var(ln_p, 0),
            D4::new(ln_t, [0.0; 4]),
            D4::new(grad_t, [0.0; 4]),
            (t_surf, D4::var(ln_ps, 1)),
            D4::var(ln_r, 2).exp(),
            (m, G),
            dm,
            Some(D4::var(accel, 3)),
        )
        .expect("dual momentum residuals");

        let (p0, ps, r) = (ln_p.exp(), ln_ps.exp(), ln_r.exp());
        let dp0 = G * m * dm / (8.0 * PI * r.powi(4));
        let want = [
            -(ps + dp0 + accel) / p0, // dR/dlnP0
            ps / p0,                  // dR/dlnPsurf
            -4.0 * dp0 / p0,          // dR/dlnR0
            1.0 / p0,                 // dR/daccel
        ];
        for i in 0..4 {
            let scale = want[i].abs().max(1.0);
            assert!(
                (r0.d[i] - want[i]).abs() <= 1e-14 * scale,
                "slot {i}: dual={} want={}",
                r0.d[i],
                want[i]
            );
        }

        // Fourth-order central finite-difference cross-check <= 1e-10
        let h = 1.0e-4;
        let eval = |v: [f64; 4]| {
            surface_residuals_momentum(
                p(v[0]),
                p(ln_t),
                p(grad_t),
                (p(8.2), p(v[1])),
                p(v[2]).exp(),
                (m, G),
                dm,
                Some(p(v[3])),
            )
            .expect("fd eval")
            .0
            .val()
        };
        let base = [ln_p, ln_ps, ln_r, accel];
        for i in 0..4 {
            let step = if i == 3 { h * accel.abs().max(1.0) } else { h };
            let at = |s: f64| {
                let mut v = base;
                v[i] += s * step;
                eval(v)
            };
            let fd = (-at(2.0) + 8.0 * at(1.0) - 8.0 * at(-1.0) + at(-2.0))
                / (12.0 * step);
            let scale = want[i].abs().max(1.0);
            assert!(
                (fd - want[i]).abs() <= 1e-10 * scale,
                "slot {i}: fd={fd} want={}",
                want[i]
            );
        }
    }
}
