// SPDX-License-Identifier: GPL-3.0-or-later
//! Pure stellar wind, fixed mass-change, and super-Eddington mass-loss kernels
//! matching MESA `26.4.1` (`star/private/winds.f90`) and frozen
//! `spyres-star::winds` (`#2205`, G12 Step 1).
//!
//! No engine coupling is done here: every function is a pure value-in /
//! value-out kernel using [`spyres_next_num::Exact`] for elementary functions
//! and [`crate::consts`] for MESA physical constants.
//!
//! Explicitly deferred to later slices:
//! - Heger, Langer & Woosley (2000) rotational wind enhancement (`omega`),
//! - critical-rotation implicit wind redo loop (`mdot_redo`),
//! - single-star Roche-lobe overflow wind (`eval_rlo_wind`),
//! - `other_wind` and `other_adjust_mdot` user hooks, and
//! - `calculate_eps_mdot` (frozen `eps_mdot.rs` requires `real(qp)` `Quad`,
//!   `AccurateReal`, `mass_utils`, and `eval_energy_integrals_kernel`; see
//!   [`find_mass_flux_f64`] for the `f64` flux mirror).

use spyres_next_num::{Exact, MathPolicy};

use crate::consts::{C_LIGHT, FOUR_PI, L_SUN, M_SUN, R_SUN, YEAR};
use crate::error::ToyError as StarError;

/// Solar metallicity adopted by Vink et al. (2001) (`star/private/winds.f90:69`).
const VINK_Z_SOLAR: f64 = 0.019;

/// Reference solar metallicity adopted by Björklund et al. (2023)
/// (`star/private/winds.f90:481`).
const BJORKLUND_Z_SOLAR: f64 = 0.014;

/// `10^x` under the policy `P` ([`MathPolicy::exp10`]).
#[inline]
fn exp10<P: MathPolicy>(x: f64) -> f64 {
    P::exp10(x)
}

/// Square `x * x`.
#[inline]
fn pow2(x: f64) -> f64 {
    x * x
}

/// Stellar wind mass-loss prescription (`cool_wind_RGB_scheme`,
/// `cool_wind_AGB_scheme`, and `hot_wind_scheme` in `star/private/winds.f90`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WindScheme {
    /// Zero wind mass loss (`""`).
    #[default]
    None,
    /// Reimers (1975) red-giant wind (`"Reimers"`).
    Reimers,
    /// Blöcker (1995) AGB superwind (`"Blocker"`).
    Blocker,
    /// Vink, de Koter & Lamers (2001) OB-star line-driven wind (`"Vink"`).
    Vink,
    /// Nieuwenhuijzen & de Jager (1990) empirical wind (`"Nieuwenhuijzen"`).
    Nieuwenhuijzen,
    /// de Jager, Nieuwenhuijzen & van der Hucht (1988) cool wind (`"de Jager"`).
    DeJager,
    /// van Loon et al. (2005) dust-driven supergiant/AGB wind (`"van Loon"`).
    VanLoon,
    /// Björklund et al. (2023) radiation-driven O-star wind (`"Bjorklund"`).
    Bjorklund,
    /// Composite Dutch wind (`"Dutch"`).
    Dutch,
    /// User-supplied `other_wind` hook (`"other"`, `winds.f90:319`; deferred).
    Other,
}

impl WindScheme {
    /// Parses a MESA wind scheme name using Fortran string equality
    /// (case-sensitive, trailing spaces ignored), matching frozen
    /// `spyres_star::winds::winds::WindScheme::parse_name` and
    /// `star/private/winds.f90:319-399`.
    #[must_use]
    pub fn parse_name(name: &str) -> Option<Self> {
        match name.trim_end_matches(' ') {
            "" => Some(Self::None),
            "other" => Some(Self::Other),
            "Reimers" => Some(Self::Reimers),
            "Blocker" => Some(Self::Blocker),
            "Vink" => Some(Self::Vink),
            "Nieuwenhuijzen" => Some(Self::Nieuwenhuijzen),
            "de Jager" => Some(Self::DeJager),
            "van Loon" => Some(Self::VanLoon),
            "Bjorklund" => Some(Self::Bjorklund),
            "Dutch" => Some(Self::Dutch),
            _ => None,
        }
    }
}

/// Low-$T_{\mathrm{eff}}$ prescription inside [`WindScheme::Dutch`]
/// (`Dutch_wind_lowT_scheme` in `star/private/winds.f90:574-593`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DutchLowTScheme {
    /// de Jager et al. (1988) cool wind (`"de Jager"`, default).
    #[default]
    DeJager,
    /// van Loon et al. (2005) dust-driven wind (`"van Loon"`).
    VanLoon,
    /// Nieuwenhuijzen & de Jager (1990) wind (`"Nieuwenhuijzen"`).
    Nieuwenhuijzen,
    /// Any other string: MESA prints a warning and returns `0.0`
    /// (`star/private/winds.f90:587-591`).
    Unknown,
}

impl DutchLowTScheme {
    /// Parses `Dutch_wind_lowT_scheme` using Fortran string equality
    /// (case-sensitive, trailing spaces ignored; `star/private/winds.f90:577-586`).
    #[must_use]
    pub fn parse_name(name: &str) -> Option<Self> {
        match name.trim_end_matches(' ') {
            "de Jager" => Some(Self::DeJager),
            "van Loon" => Some(Self::VanLoon),
            "Nieuwenhuijzen" => Some(Self::Nieuwenhuijzen),
            _ => None,
        }
    }
}

/// Reimers (1975) red-giant wind mass-loss rate (`Msun yr^-1`, positive for
/// mass loss; `star/private/winds.f90:323, 363`).
///
/// Inputs: `l_surf` (`erg s^-1`), `m_surf` (`g`), `r_surf` (`cm`),
/// `eta` (`Reimers_scaling_factor`, dimensionless).
#[must_use]
#[inline]
pub fn eval_reimers_wind(
    l_surf: f64,
    m_surf: f64,
    r_surf: f64,
    eta: f64,
) -> f64 {
    (4.0e-13 * (l_surf * r_surf / m_surf) / (L_SUN * R_SUN / M_SUN)) * eta
}

/// Blöcker (1995) AGB superwind mass-loss rate (`Msun yr^-1`, positive for
/// mass loss; `eval_blocker_wind`, `star/private/winds.f90:556-561`).
///
/// Inputs: `l_surf` (`erg s^-1`), `m_surf` (`g`), `r_surf` (`cm`),
/// `eta` (`Blocker_scaling_factor`, dimensionless).
#[must_use]
#[inline]
pub fn eval_blocker_wind_with<P: MathPolicy>(
    l_surf: f64,
    m_surf: f64,
    r_surf: f64,
    eta: f64,
) -> f64 {
    let w_reimers_1 =
        4.0e-13 * (l_surf * r_surf / m_surf) / (L_SUN * R_SUN / M_SUN);
    w_reimers_1
        * eta
        * 4.83e-9
        * P::pow(m_surf / M_SUN, -2.1)
        * P::pow(l_surf / L_SUN, 2.7)
}

/// [`eval_blocker_wind_with`] under [`Exact`], the engine's policy.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn eval_blocker_wind(
    l_surf: f64,
    m_surf: f64,
    r_surf: f64,
    eta: f64,
) -> f64 {
    eval_blocker_wind_with::<Exact>(l_surf, m_surf, r_surf, eta)
}

/// Vink, de Koter & Lamers (2001) OB-star line-driven wind mass-loss rate
/// (`Msun yr^-1`, positive for mass loss; `eval_Vink_wind`,
/// `star/private/winds.f90:500-553`).
///
/// Includes the metallicity-dependent bistability jump ramp over
/// `[22_500, 27_500] K` with `Z_solar = 0.019`.
///
/// Inputs: `l_surf` (`erg s^-1`), `m_surf` (`g`), `t_surf` (`K`),
/// `z_surf` (mass fraction, dimensionless), `eta` (`Vink_scaling_factor`).
#[must_use]
pub fn eval_vink_wind_with<P: MathPolicy>(
    l_surf: f64,
    m_surf: f64,
    t_surf: f64,
    z_surf: f64,
    eta: f64,
) -> f64 {
    // `star/private/winds.f90:504-516`
    let alfa = if t_surf > 27_500.0 {
        1.0
    } else if t_surf < 22_500.0 {
        0.0
    } else {
        let teff_jump = 1.0e3
            * (61.2
                + 2.59 * (-13.636 + 0.889 * P::log10(z_surf / VINK_Z_SOLAR)));
        let d_t = 100.0;
        if t_surf > teff_jump + d_t {
            1.0
        } else if t_surf < teff_jump - d_t {
            0.0
        } else {
            0.5 * (t_surf - (teff_jump - d_t)) / d_t
        }
    };

    // `star/private/winds.f90:518-531`
    let w1 = if alfa > 0.0 {
        let vinf_div_vesc = 2.6 * P::pow(z_surf / VINK_Z_SOLAR, 0.13);
        let log_mdot = -6.697 + 2.194 * P::log10(l_surf / L_SUN / 1.0e5)
            - 1.313 * P::log10(m_surf / M_SUN / 30.0)
            - 1.226 * P::log10(vinf_div_vesc / 2.0)
            + 0.933 * P::log10(t_surf / 4.0e4)
            - 10.92 * pow2(P::log10(t_surf / 4.0e4))
            + 0.85 * P::log10(z_surf / VINK_Z_SOLAR);
        exp10::<P>(log_mdot)
    } else {
        0.0
    };

    // `star/private/winds.f90:534-547`
    let w2 = if alfa < 1.0 {
        let vinf_div_vesc = 1.3 * P::pow(z_surf / VINK_Z_SOLAR, 0.13);
        let log_mdot = -6.688 + 2.210 * P::log10(l_surf / L_SUN / 1.0e5)
            - 1.339 * P::log10(m_surf / M_SUN / 30.0)
            - 1.601 * P::log10(vinf_div_vesc / 2.0)
            + 1.07 * P::log10(t_surf / 2.0e4)
            + 0.85 * P::log10(z_surf / VINK_Z_SOLAR);
        exp10::<P>(log_mdot)
    } else {
        0.0
    };

    (alfa * w1 + (1.0 - alfa) * w2) * eta
}

/// [`eval_vink_wind_with`] under [`Exact`], the engine's policy.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn eval_vink_wind(
    l_surf: f64,
    m_surf: f64,
    t_surf: f64,
    z_surf: f64,
    eta: f64,
) -> f64 {
    eval_vink_wind_with::<Exact>(l_surf, m_surf, t_surf, z_surf, eta)
}

/// Björklund et al. (2023) radiation-driven O-star wind mass-loss rate
/// (`Msun yr^-1`, positive for mass loss; `eval_Bjorklund_wind`,
/// `star/private/winds.f90:479-495`).
///
/// Inputs: `l_surf` (`erg s^-1`), `m_surf` (`g`), `t_surf` (`K`),
/// `z_surf` (mass fraction), `cgrav_surf` (`cm^3 g^-1 s^-2`),
/// `eta` (`Bjorklund_scaling_factor`).
#[must_use]
pub fn eval_bjorklund_wind_with<P: MathPolicy>(
    l_surf: f64,
    m_surf: f64,
    t_surf: f64,
    z_surf: f64,
    cgrav_surf: f64,
    eta: f64,
) -> f64 {
    let m_eff = m_surf
        * (1.0 - 0.34 * l_surf / (FOUR_PI * C_LIGHT * cgrav_surf * m_surf));
    let log_w = -5.52 + 2.39 * P::log10(l_surf / (1.0e6 * L_SUN))
        - 1.48 * P::log10(m_eff / (4.5e1 * M_SUN))
        + 2.12 * P::log10(t_surf / 4.5e4)
        + (0.75 - 1.87 * P::log10(t_surf / 4.5e4))
            * P::log10(z_surf / BJORKLUND_Z_SOLAR);
    eta * exp10::<P>(log_w)
}

/// [`eval_bjorklund_wind_with`] under [`Exact`], the engine's policy.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn eval_bjorklund_wind(
    l_surf: f64,
    m_surf: f64,
    t_surf: f64,
    z_surf: f64,
    cgrav_surf: f64,
    eta: f64,
) -> f64 {
    eval_bjorklund_wind_with::<Exact>(
        l_surf, m_surf, t_surf, z_surf, cgrav_surf, eta,
    )
}

/// Nieuwenhuijzen & de Jager (1990) empirical wind mass-loss rate
/// (`Msun yr^-1`, positive for mass loss; `eval_Nieuwenhuijzen_wind`,
/// `star/private/winds.f90:619-632`).
///
/// Inputs: `l_surf` (`erg s^-1`), `m_surf` (`g`), `r_surf` (`cm`),
/// `eta` (`Nieuwenhuijzen_scaling_factor`).
#[must_use]
#[inline]
pub fn eval_nieuwenhuijzen_wind_with<P: MathPolicy>(
    l_surf: f64,
    m_surf: f64,
    r_surf: f64,
    eta: f64,
) -> f64 {
    let log_w = -14.02
        + 1.24 * P::log10(l_surf / L_SUN)
        + 0.16 * P::log10(m_surf / M_SUN)
        + 0.81 * P::log10(r_surf / R_SUN);
    eta * exp10::<P>(log_w)
}

/// [`eval_nieuwenhuijzen_wind_with`] under [`Exact`], the engine's policy.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn eval_nieuwenhuijzen_wind(
    l_surf: f64,
    m_surf: f64,
    r_surf: f64,
    eta: f64,
) -> f64 {
    eval_nieuwenhuijzen_wind_with::<Exact>(l_surf, m_surf, r_surf, eta)
}

/// de Jager et al. (1988) cool-star wind mass-loss rate (`Msun yr^-1`,
/// positive for mass loss; `eval_de_Jager_wind`,
/// `star/private/winds.f90:596-606`).
///
/// Inputs: `l_surf` (`erg s^-1`), `t_surf` (`K`), `eta`
/// (`de_Jager_scaling_factor`).
#[must_use]
#[inline]
pub fn eval_de_jager_wind_with<P: MathPolicy>(
    l_surf: f64,
    t_surf: f64,
    eta: f64,
) -> f64 {
    let log_w =
        1.769 * P::log10(l_surf / L_SUN) - 1.676 * P::log10(t_surf) - 8.158;
    eta * exp10::<P>(log_w)
}

/// [`eval_de_jager_wind_with`] under [`Exact`], the engine's policy.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn eval_de_jager_wind(l_surf: f64, t_surf: f64, eta: f64) -> f64 {
    eval_de_jager_wind_with::<Exact>(l_surf, t_surf, eta)
}

/// van Loon et al. (2005) dust-driven supergiant/AGB wind mass-loss rate
/// (`Msun yr^-1`, positive for mass loss; `eval_van_Loon_wind`,
/// `star/private/winds.f90:609-616`).
///
/// Inputs: `l_surf` (`erg s^-1`), `t_surf` (`K`), `eta`
/// (`van_Loon_scaling_factor`).
#[must_use]
#[inline]
pub fn eval_van_loon_wind_with<P: MathPolicy>(
    l_surf: f64,
    t_surf: f64,
    eta: f64,
) -> f64 {
    let log_w = -5.65 + 1.05 * P::log10(l_surf / (1.0e4 * L_SUN))
        - 6.3 * P::log10(t_surf / 3.5e3);
    eta * exp10::<P>(log_w)
}

/// [`eval_van_loon_wind_with`] under [`Exact`], the engine's policy.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn eval_van_loon_wind(l_surf: f64, t_surf: f64, eta: f64) -> f64 {
    eval_van_loon_wind_with::<Exact>(l_surf, t_surf, eta)
}

/// Nugis & Lamers (2000) Wolf-Rayet wind mass-loss rate (`Msun yr^-1`,
/// positive for mass loss; `eval_highT_Dutch`,
/// `star/private/winds.f90:567-568`).
///
/// Inputs: `l_surf` (`erg s^-1`), `y_surf` and `z_surf` (mass fractions),
/// `eta` (`Dutch_scaling_factor`).
#[must_use]
#[inline]
pub fn eval_nugis_lamers_wind_with<P: MathPolicy>(
    l_surf: f64,
    y_surf: f64,
    z_surf: f64,
    eta: f64,
) -> f64 {
    1.0e-11
        * P::pow(l_surf / L_SUN, 1.29)
        * P::pow(y_surf, 1.7)
        * P::sqrt(z_surf)
        * eta
}

/// [`eval_nugis_lamers_wind_with`] under [`Exact`], the engine's policy.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn eval_nugis_lamers_wind(
    l_surf: f64,
    y_surf: f64,
    z_surf: f64,
    eta: f64,
) -> f64 {
    eval_nugis_lamers_wind_with::<Exact>(l_surf, y_surf, z_surf, eta)
}

/// Composite Dutch wind mass-loss rate (`Msun yr^-1`, positive for mass
/// loss; `star/private/winds.f90:342-356, 564-593`).
///
/// Uses the high-$T$ branch (`Nugis-Lamers` for `x_surf < 0.4`, else `Vink`)
/// for `t_surf >= 11_000 K`, the selected `low_t_scheme` for
/// `t_surf <= 10_000 K`, and linear blending in `t_surf` between them.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn eval_dutch_wind_with<P: MathPolicy>(
    l_surf: f64,
    m_surf: f64,
    r_surf: f64,
    t_surf: f64,
    x_surf: f64,
    y_surf: f64,
    z_surf: f64,
    low_t_scheme: DutchLowTScheme,
    eta: f64,
) -> f64 {
    let eval_high = || {
        if x_surf < 0.4 {
            eval_nugis_lamers_wind_with::<P>(l_surf, y_surf, z_surf, 1.0)
        } else {
            eval_vink_wind_with::<P>(l_surf, m_surf, t_surf, z_surf, 1.0)
        }
    };
    let eval_low = || match low_t_scheme {
        DutchLowTScheme::DeJager => {
            eval_de_jager_wind_with::<P>(l_surf, t_surf, 1.0)
        }
        DutchLowTScheme::VanLoon => {
            eval_van_loon_wind_with::<P>(l_surf, t_surf, 1.0)
        }
        DutchLowTScheme::Nieuwenhuijzen => {
            eval_nieuwenhuijzen_wind_with::<P>(l_surf, m_surf, r_surf, 1.0)
        }
        DutchLowTScheme::Unknown => 0.0,
    };
    let (t_high, t_low) = (11_000.0, 10_000.0);
    #[allow(clippy::float_cmp)]
    let w = if eta == 0.0 {
        0.0
    } else if t_surf <= t_low {
        eval_low()
    } else if t_surf >= t_high {
        eval_high()
    } else {
        let w1 = eval_low();
        let w2 = eval_high();
        let alfa = (t_surf - t_low) / (t_high - t_low);
        (1.0 - alfa) * w1 + alfa * w2
    };
    eta * w
}

/// [`eval_dutch_wind_with`] under [`Exact`], the engine's policy.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn eval_dutch_wind(
    l_surf: f64,
    m_surf: f64,
    r_surf: f64,
    t_surf: f64,
    x_surf: f64,
    y_surf: f64,
    z_surf: f64,
    low_t_scheme: DutchLowTScheme,
    eta: f64,
) -> f64 {
    eval_dutch_wind_with::<Exact>(
        l_surf,
        m_surf,
        r_surf,
        t_surf,
        x_surf,
        y_surf,
        z_surf,
        low_t_scheme,
        eta,
    )
}

/// Super-Eddington wind mass-loss rate (`g s^-1`, `>= 0.0`;
/// `eval_super_eddington_wind`, `star/private/winds.f90:637-658`).
///
/// Inputs: `l_surf` (`erg s^-1`), `m_surf` (`g`), `r_surf` (`cm`),
/// `prev_ledd` (`erg s^-1`), `cgrav_surf` (`cm^3 g^-1 s^-2`),
/// `scaling_factor` (`super_eddington_scaling_factor`),
/// `ledd_factor` (`super_eddington_wind_Ledd_factor`).
#[must_use]
pub fn eval_super_eddington_wind(
    l_surf: f64,
    m_surf: f64,
    r_surf: f64,
    prev_ledd: f64,
    cgrav_surf: f64,
    scaling_factor: f64,
    ledd_factor: f64,
) -> f64 {
    if scaling_factor <= 0.0 {
        return 0.0;
    }
    let leff = l_surf / ledd_factor;
    if leff <= prev_ledd {
        return 0.0;
    }
    let vesc2 = 2.0 * cgrav_surf * m_surf / r_surf;
    scaling_factor * (leff - prev_ledd) / (0.5 * vesc2)
}

/// MESA's default `surf_avg_tau` (`controls.defaults`), the optical depth
/// to which [`eval_ledd_with`] averages.
pub const SURF_AVG_TAU: f64 = 100.0;

/// MESA's `eval_Ledd` (`star/private/star_utils.f90:1771-1796`): the
/// Eddington luminosity `4 pi c G m(1) / kap` (`erg s^-1`) averaged by mass
/// over the outer cells, from the surface face at `tau_surf` (MESA's
/// `tau_factor * tau_base`) down to optical depth `surf_avg_tau`, with the
/// optical depth of each cell `dm kap / (4 pi rmid^2)` (`get_dtau1`,
/// `:846-868`) and `rmid` the middle by volume (`set_rmid`,
/// `:1052-1062`), in MESA's order. `0` when `cgrav <= 0`.
///
/// Inputs, surface first, `nz` each: `dm` (g), `kap` (cm^2 g^-1), the
/// outer face radii `r` (cm); `r_center` (cm), `m_grav1` (g, the mass at
/// the surface face), `cgrav` (cm^3 g^-1 s^-2).
///
/// # Errors
/// When the arrays differ in length or are empty, or the outer cell's
/// optical depth is not finite (`get_dtau1` stops the run there).
#[allow(clippy::too_many_arguments)]
pub fn eval_ledd_with<P: MathPolicy>(
    dm: &[f64],
    kap: &[f64],
    r: &[f64],
    r_center: f64,
    m_grav1: f64,
    cgrav: f64,
    tau_surf: f64,
    surf_avg_tau: f64,
) -> Result<f64, StarError> {
    let nz = dm.len();
    if nz == 0 || kap.len() != nz || r.len() != nz {
        return Err(StarError::Model(format!(
            "eval_Ledd: {nz} cell masses, {} opacities, {} radii",
            kap.len(),
            r.len()
        )));
    }
    if cgrav <= 0.0 {
        return Ok(0.0);
    }
    let xmstar: f64 = dm.iter().sum();
    let rmid = |k: usize| {
        let r003 = r[k] * r[k] * r[k];
        let rp1 = if k + 1 < nz { r[k + 1] } else { r_center };
        P::pow(0.5 * (r003 + rp1 * rp1 * rp1), 1.0 / 3.0)
    };
    let dtau_of = |k: usize| {
        let rm = rmid(k);
        dm[k] * kap[k] / (FOUR_PI * rm * rm)
    };
    let dtau1 = dtau_of(0);
    if !dtau1.is_finite() {
        return Err(StarError::Model(format!(
            "eval_Ledd: optical depth of the outer cell {dtau1:e} \
             (get_dtau1, star_utils.f90:856-866)"
        )));
    }
    let mut dtau = dtau1;
    let mut tau = tau_surf;
    let dq0 = dm[0] / xmstar;
    let mut dqsum = dq0;
    let mut sum = dq0 * FOUR_PI * C_LIGHT * cgrav * m_grav1 / kap[0];
    for k in 1..nz {
        tau += dtau;
        if tau > surf_avg_tau {
            break;
        }
        dtau = dtau_of(k);
        let dq = dm[k] / xmstar;
        dqsum += dq;
        sum += dq * FOUR_PI * C_LIGHT * cgrav * m_grav1 / kap[k];
    }
    Ok(sum / dqsum)
}

/// MESA's override of the mass-change rate by the super-Eddington wind
/// (`compute_delta_m`, `star/private/adjust_mass.f90:41-48`): where that
/// wind is non-zero and removes more than `mstar_dot` does, the rate is
/// minus the wind, capped at `max_wind` (`Msun yr^-1`, when positive).
#[must_use]
pub fn super_eddington_override(
    mstar_dot: f64,
    super_eddington_mdot: f64,
    max_wind: f64,
) -> f64 {
    #[allow(clippy::float_cmp)]
    if super_eddington_mdot != 0.0 && super_eddington_mdot > -mstar_dot {
        if max_wind > 0.0 && max_wind * M_SUN / YEAR < super_eddington_mdot {
            -max_wind * M_SUN / YEAR
        } else {
            -super_eddington_mdot
        }
    } else {
        mstar_dot
    }
}

/// Maximum `|mdot|` (`g s^-1`) for `&star_job` mass relaxation
/// (`relax_mass`, `star/private/relax.f90:207-313`,
/// `lg_max_abs_mdot <= -100.0` picks MESA's mass-dependent default).
///
/// Inputs: `star_mass_msun` (`Msun`), `lg_max_abs_mdot`
/// (`log10(|mdot| / (Msun yr^-1))`).
#[must_use]
pub fn relax_max_abs_mdot_with<P: MathPolicy>(
    star_mass_msun: f64,
    lg_max_abs_mdot: f64,
) -> f64 {
    let lg = if lg_max_abs_mdot <= -100.0 {
        if star_mass_msun < 0.003 {
            -7.0
        } else if star_mass_msun < 0.006 {
            -6.3
        } else if star_mass_msun < 0.01 {
            -6.0
        } else if star_mass_msun < 0.1 {
            -4.0
        } else {
            -3.0
        }
    } else {
        lg_max_abs_mdot
    };
    exp10::<P>(lg) * (M_SUN / YEAR)
}

/// [`relax_max_abs_mdot_with`] under [`Exact`], the engine's policy.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn relax_max_abs_mdot(star_mass_msun: f64, lg_max_abs_mdot: f64) -> f64 {
    relax_max_abs_mdot_with::<Exact>(star_mass_msun, lg_max_abs_mdot)
}

/// Wind and fixed mass-change controls with MESA `26.4.1` defaults
/// (`star/defaults/controls.defaults`).
#[derive(Debug, Clone, PartialEq)]
pub struct WindControls {
    /// Cool wind scheme on RGB (`cool_wind_RGB_scheme`).
    pub cool_wind_rgb_scheme: WindScheme,
    /// Cool wind scheme on AGB (`cool_wind_AGB_scheme`).
    pub cool_wind_agb_scheme: WindScheme,
    /// Hot wind scheme (`hot_wind_scheme`).
    pub hot_wind_scheme: WindScheme,
    /// Low-$T$ branch for [`WindScheme::Dutch`] (`Dutch_wind_lowT_scheme`).
    pub dutch_wind_lowt_scheme: DutchLowTScheme,
    /// Temperature below which only cool wind applies (`cool_wind_full_on_T`, `K`).
    pub cool_wind_full_on_t: f64,
    /// Temperature above which only hot wind applies (`hot_wind_full_on_T`, `K`).
    pub hot_wind_full_on_t: f64,
    /// Central `he4` threshold switching RGB to AGB wind when central `h1 < 0.01`
    /// (`rgb_to_agb_wind_switch`).
    pub rgb_to_agb_wind_switch: f64,
    /// Reimers scaling factor (`Reimers_scaling_factor`).
    pub reimers_scaling_factor: f64,
    /// Blöcker scaling factor (`Blocker_scaling_factor`).
    pub blocker_scaling_factor: f64,
    /// Vink scaling factor (`Vink_scaling_factor`).
    pub vink_scaling_factor: f64,
    /// Nieuwenhuijzen scaling factor (`Nieuwenhuijzen_scaling_factor`).
    pub nieuwenhuijzen_scaling_factor: f64,
    /// de Jager scaling factor (`de_Jager_scaling_factor`).
    pub de_jager_scaling_factor: f64,
    /// van Loon scaling factor (`van_Loon_scaling_factor`).
    pub van_loon_scaling_factor: f64,
    /// Björklund scaling factor (`Bjorklund_scaling_factor`).
    pub bjorklund_scaling_factor: f64,
    /// Dutch scaling factor (`Dutch_scaling_factor`).
    pub dutch_scaling_factor: f64,
    /// Explicit mass-change rate (`mass_change`, `Msun yr^-1`; positive for
    /// accretion, negative for mass loss).
    pub mass_change: f64,
    /// Timestep above which wind-scheme mass loss is full strength
    /// (`mass_change_full_on_dt`, `s`).
    pub mass_change_full_on_dt: f64,
    /// Timestep below which wind-scheme mass loss is zero
    /// (`mass_change_full_off_dt`, `s`).
    pub mass_change_full_off_dt: f64,
    /// Minimum wind mass-loss rate (`min_wind`, `Msun yr^-1`).
    pub min_wind: f64,
    /// Maximum wind mass-loss rate (`max_wind`, `Msun yr^-1`; `<= 0` disables).
    pub max_wind: f64,
    /// Super-Eddington wind scaling factor (`super_eddington_scaling_factor`).
    pub super_eddington_scaling_factor: f64,
    /// Divisor on `L` for super-Eddington wind onset
    /// (`super_eddington_wind_Ledd_factor`).
    pub super_eddington_wind_ledd_factor: f64,
    /// `L / L_Edd` where wind boost begins (`wind_boost_full_off_L_div_Ledd`).
    pub wind_boost_full_off_l_div_ledd: f64,
    /// `L / L_Edd` where wind boost saturates (`wind_boost_full_on_L_div_Ledd`).
    pub wind_boost_full_on_l_div_ledd: f64,
    /// Maximum multiplicative wind boost (`super_eddington_wind_max_boost`).
    pub super_eddington_wind_max_boost: f64,
    /// Central temperature above which wind mass loss vanishes
    /// (`max_T_center_for_any_mass_loss`, `K`).
    pub max_t_center_for_any_mass_loss: f64,
    /// Central temperature above which wind mass loss tapers down
    /// (`max_T_center_for_full_mass_loss`, `K`).
    pub max_t_center_for_full_mass_loss: f64,
    /// Suppress wind when `h_env_mass < limit` (`wind_H_envelope_limit`, `Msun`).
    pub wind_h_envelope_limit: f64,
    /// Suppress wind when `h_he_env_mass < limit` (`wind_H_He_envelope_limit`, `Msun`).
    pub wind_h_he_envelope_limit: f64,
    /// Suppress wind when `he_layer_mass < limit` (`wind_He_layer_limit`, `Msun`).
    pub wind_he_layer_limit: f64,
    /// Exponent of the rotational boost `(1 - v/v_crit)^-power`
    /// (`mdot_omega_power`; `<= 0` turns the boost off), read only while
    /// rotation evolves ([`rotation_enhancement`]).
    pub mdot_omega_power: f64,
    /// Cap on the rotational boost factor (`max_rotational_mdot_boost`;
    /// `<= 0` no cap).
    pub max_rotational_mdot_boost: f64,
    /// Cap on the boosted rate as a multiple of the previous step's
    /// (`max_mdot_jump_for_rotation`).
    pub max_mdot_jump_for_rotation: f64,
    /// Cap on the boosted rate as a fraction of `M / t_KH`
    /// (`rotational_mdot_kh_fac`).
    pub rotational_mdot_kh_fac: f64,
    /// Cap on the boosted rate as a multiple of the unboosted rate
    /// (`rotational_mdot_boost_fac`).
    pub rotational_mdot_boost_fac: f64,
}

impl Default for WindControls {
    fn default() -> Self {
        Self {
            cool_wind_rgb_scheme: WindScheme::None,
            cool_wind_agb_scheme: WindScheme::None,
            hot_wind_scheme: WindScheme::None,
            dutch_wind_lowt_scheme: DutchLowTScheme::DeJager,
            cool_wind_full_on_t: 8.0e3,
            hot_wind_full_on_t: 1.2e4,
            rgb_to_agb_wind_switch: 1.0e-4,
            reimers_scaling_factor: 0.0,
            blocker_scaling_factor: 0.0,
            vink_scaling_factor: 0.0,
            nieuwenhuijzen_scaling_factor: 0.0,
            de_jager_scaling_factor: 0.0,
            van_loon_scaling_factor: 0.0,
            bjorklund_scaling_factor: 0.0,
            dutch_scaling_factor: 0.0,
            mass_change: 0.0,
            mass_change_full_on_dt: 1.0e-99,
            mass_change_full_off_dt: 1.0e-99,
            min_wind: 0.0,
            max_wind: 0.0,
            super_eddington_scaling_factor: 0.0,
            super_eddington_wind_ledd_factor: 1.0,
            wind_boost_full_off_l_div_ledd: 1.5,
            wind_boost_full_on_l_div_ledd: 5.0,
            super_eddington_wind_max_boost: 1.0,
            max_t_center_for_any_mass_loss: 2.0e9,
            max_t_center_for_full_mass_loss: 1.0e9,
            wind_h_envelope_limit: 0.0,
            wind_h_he_envelope_limit: 0.0,
            wind_he_layer_limit: 0.0,
            mdot_omega_power: 0.43,
            max_rotational_mdot_boost: 1.0e4,
            max_mdot_jump_for_rotation: 2.0,
            rotational_mdot_kh_fac: 0.3,
            rotational_mdot_boost_fac: 1.0e5,
        }
    }
}

impl WindControls {
    fn scheme_eta(&self, scheme: WindScheme) -> f64 {
        match scheme {
            WindScheme::None | WindScheme::Other => 0.0,
            WindScheme::Reimers => self.reimers_scaling_factor,
            WindScheme::Blocker => self.blocker_scaling_factor,
            WindScheme::Vink => self.vink_scaling_factor,
            WindScheme::Nieuwenhuijzen => self.nieuwenhuijzen_scaling_factor,
            WindScheme::DeJager => self.de_jager_scaling_factor,
            WindScheme::VanLoon => self.van_loon_scaling_factor,
            WindScheme::Bjorklund => self.bjorklund_scaling_factor,
            WindScheme::Dutch => self.dutch_scaling_factor,
        }
    }
}

/// Stellar surface and core inputs for [`eval_mdot`] (CGS / dimensionless).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindStarInputs {
    /// Photospheric luminosity (`erg s^-1`).
    pub l_surf: f64,
    /// Stellar mass (`g`).
    pub m_surf: f64,
    /// Photospheric radius (`cm`, `sqrt(L / (pi * a * c * T_eff^4))`).
    pub r_surf: f64,
    /// Effective temperature (`K`).
    pub t_surf: f64,
    /// Surface gravity constant (`cm^3 g^-1 s^-2`).
    pub cgrav_surf: f64,
    /// Surface `h1` mass fraction.
    pub surface_h1: f64,
    /// Surface `he4` mass fraction.
    pub surface_he4: f64,
    /// Surface metallicity (`Zbase` when `>= 0`, else `1 - (X + Y)`).
    pub z_surf: f64,
    /// Central `h1` mass fraction (selects RGB vs AGB cool wind).
    pub center_h1: f64,
    /// Central `he4` mass fraction (selects RGB vs AGB cool wind).
    pub center_he4: f64,
    /// Start-of-step Eddington luminosity (`erg s^-1`, `prev_Ledd`).
    pub prev_ledd: f64,
    /// Start-of-step central temperature (`K`, `starting_T_center`).
    pub starting_t_center: f64,
    /// Current timestep (`s`).
    pub dt: f64,
    /// Total star mass (`Msun`) for envelope-mass wind limits.
    pub star_mass_msun: f64,
    /// Helium core mass (`Msun`) for envelope-mass wind limits.
    pub he_core_mass_msun: f64,
    /// Carbon-oxygen core mass (`Msun`) for envelope-mass wind limits.
    pub co_core_mass_msun: f64,
}

/// Output of [`eval_mdot`] (CGS).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindResult {
    /// Net mass-change rate (`g s^-1`; negative for mass loss, positive for
    /// accretion).
    pub mstar_dot: f64,
    /// Super-Eddington wind component (`g s^-1`, `>= 0.0`).
    pub super_eddington_mdot: f64,
    /// Whether a wind prescription (rather than `mass_change` or
    /// super-Eddington wind) set the rate.
    pub using_wind_scheme: bool,
}

#[allow(clippy::too_many_arguments)]
fn eval_scheme_checked<P: MathPolicy>(
    scheme: WindScheme,
    dutch_low_t: DutchLowTScheme,
    eta: f64,
    star: &WindStarInputs,
    other_wind: Option<&crate::hooks::OtherWindRule>,
) -> Result<f64, StarError> {
    if scheme == WindScheme::None {
        return Ok(0.0);
    }
    if scheme == WindScheme::Other {
        let rule = other_wind.ok_or_else(|| {
            StarError::Model(
                "other_wind hook is not supported in pure wind kernel"
                    .to_owned(),
            )
        })?;
        return crate::hooks::check_other_wind(rule, star)
            .map_err(StarError::Model)?
            .ok_or_else(|| {
                StarError::Model(
                    "other_wind hook returned no mass-loss rate".to_owned(),
                )
            });
    }
    // `star/private/winds.f90:323-330`
    let wind = 4.0e-13 * (star.l_surf * star.r_surf / star.m_surf)
        / (L_SUN * R_SUN / M_SUN);
    if wind <= 0.0 || !wind.is_finite() {
        return Err(StarError::Model(format!(
            "bad value for wind: {wind:e} (L={:e}, R={:e}, M={:e})",
            star.l_surf, star.r_surf, star.m_surf
        )));
    }
    let w = match scheme {
        WindScheme::None | WindScheme::Other => 0.0,
        WindScheme::Reimers => {
            eval_reimers_wind(star.l_surf, star.m_surf, star.r_surf, eta)
        }
        WindScheme::Blocker => eval_blocker_wind_with::<P>(
            star.l_surf,
            star.m_surf,
            star.r_surf,
            eta,
        ),
        WindScheme::Vink => eval_vink_wind_with::<P>(
            star.l_surf,
            star.m_surf,
            star.t_surf,
            star.z_surf,
            eta,
        ),
        WindScheme::Nieuwenhuijzen => eval_nieuwenhuijzen_wind_with::<P>(
            star.l_surf,
            star.m_surf,
            star.r_surf,
            eta,
        ),
        WindScheme::DeJager => {
            eval_de_jager_wind_with::<P>(star.l_surf, star.t_surf, eta)
        }
        WindScheme::VanLoon => {
            eval_van_loon_wind_with::<P>(star.l_surf, star.t_surf, eta)
        }
        WindScheme::Bjorklund => eval_bjorklund_wind_with::<P>(
            star.l_surf,
            star.m_surf,
            star.t_surf,
            star.z_surf,
            star.cgrav_surf,
            eta,
        ),
        WindScheme::Dutch => eval_dutch_wind_with::<P>(
            star.l_surf,
            star.m_surf,
            star.r_surf,
            star.t_surf,
            star.surface_h1,
            star.surface_he4,
            star.z_surf,
            dutch_low_t,
            eta,
        ),
    };
    Ok(w)
}

fn apply_wind_post_gates(
    ctrl: &WindControls,
    star: &WindStarInputs,
    mut wind_mdot: f64,
) -> f64 {
    // 5. Super-Eddington wind boost (`winds.f90:216-236`).
    if wind_mdot >= 0.0 && ctrl.super_eddington_scaling_factor <= 0.0 {
        let l_div_ledd = star.l_surf / star.prev_ledd;
        let full_off = ctrl.wind_boost_full_off_l_div_ledd;
        if l_div_ledd > full_off {
            let full_on = ctrl.wind_boost_full_on_l_div_ledd;
            let max_boost = ctrl.super_eddington_wind_max_boost;
            let boost = if l_div_ledd >= full_on {
                max_boost
            } else {
                1.0 + (max_boost - 1.0) * (l_div_ledd - full_off)
                    / (full_on - full_off)
            };
            wind_mdot *= boost;
        }
    }

    // 6. `min_wind` and `max_wind` (`winds.f90:240-252`).
    if wind_mdot >= 0.0 && ctrl.min_wind > 0.0 {
        let min_w = ctrl.min_wind * M_SUN / YEAR;
        if wind_mdot < min_w {
            wind_mdot = min_w;
        }
    }
    if wind_mdot >= 0.0 && ctrl.max_wind > 0.0 {
        let max_w = ctrl.max_wind * M_SUN / YEAR;
        if wind_mdot > max_w {
            wind_mdot = max_w;
        }
    }

    // 7. Central-temperature mass-loss taper (`winds.f90:255-268`).
    if wind_mdot >= 0.0 {
        if star.starting_t_center > ctrl.max_t_center_for_any_mass_loss {
            wind_mdot = 0.0;
        } else if star.starting_t_center > ctrl.max_t_center_for_full_mass_loss
        {
            wind_mdot *= (ctrl.max_t_center_for_any_mass_loss
                - star.starting_t_center)
                / (ctrl.max_t_center_for_any_mass_loss
                    - ctrl.max_t_center_for_full_mass_loss);
        }
    }

    // 8. Envelope-mass wind limits (`winds.f90:270-285`).
    if wind_mdot >= 0.0 {
        let h_env_mass = star.star_mass_msun - star.he_core_mass_msun;
        let h_he_env_mass = star.star_mass_msun - star.co_core_mass_msun;
        let he_layer_mass = star.he_core_mass_msun - star.co_core_mass_msun;
        if (ctrl.wind_h_envelope_limit > 0.0
            && h_env_mass < ctrl.wind_h_envelope_limit)
            || (ctrl.wind_h_he_envelope_limit > 0.0
                && h_he_env_mass < ctrl.wind_h_he_envelope_limit)
            || (ctrl.wind_he_layer_limit > 0.0
                && he_layer_mass < ctrl.wind_he_layer_limit)
        {
            wind_mdot = 0.0;
        }
    }

    wind_mdot
}

/// Evaluates the non-rotating wind and fixed `mass_change` rate matching
/// MESA's `do_set_mdot` (`star/private/winds.f90:54-287`).
///
/// Sign convention: `mstar_dot < 0` is mass loss, `mstar_dot > 0` is accretion.
///
/// # Errors
/// Returns [`StarError::Model`] if `hot_wind_full_on_t < cool_wind_full_on_t`,
/// if a requested scheme is [`WindScheme::Other`] (deferred), or if the
/// Reimers base wind is non-positive or non-finite.
pub fn eval_mdot_with<P: MathPolicy>(
    ctrl: &WindControls,
    star: &WindStarInputs,
) -> Result<WindResult, StarError> {
    eval_mdot_with_hook::<P>(ctrl, star, None)
}

/// [`eval_mdot_with`], evaluating [`WindScheme::Other`] through `other_wind`
/// when supplied. Still returns [`StarError::Model`] when
/// [`WindScheme::Other`] is active without a hook.
///
/// # Errors
/// As [`eval_mdot_with`], plus any error returned by `other_wind`.
pub fn eval_mdot_with_hook<P: MathPolicy>(
    ctrl: &WindControls,
    star: &WindStarInputs,
    other_wind: Option<&crate::hooks::OtherWindRule>,
) -> Result<WindResult, StarError> {
    let mut wind_mdot = 0.0_f64;
    let mut using_wind_scheme = false;

    // 1. Super-Eddington wind (`winds.f90:92-102, 637-658`).
    let sedd_mdot = eval_super_eddington_wind(
        star.l_surf,
        star.m_surf,
        star.r_surf,
        star.prev_ledd,
        star.cgrav_surf,
        ctrl.super_eddington_scaling_factor,
        ctrl.super_eddington_wind_ledd_factor,
    );
    if sedd_mdot > wind_mdot {
        wind_mdot = sedd_mdot;
    }

    // 2. Explicit `mass_change` (`Msun yr^-1`, positive = accretion -> negative
    //    `wind_mdot`, `winds.f90:133-141`).
    #[allow(clippy::float_cmp)]
    if (ctrl.mass_change > 0.0 && wind_mdot == 0.0)
        || (ctrl.mass_change < 0.0
            && -ctrl.mass_change * M_SUN / YEAR > wind_mdot)
    {
        wind_mdot = -ctrl.mass_change * M_SUN / YEAR;
    }

    // `star/private/winds.f90:144-148`.
    if ctrl.hot_wind_full_on_t < ctrl.cool_wind_full_on_t {
        return Err(StarError::Model(
            "hot_wind_full_on_t < cool_wind_full_on_t".to_owned(),
        ));
    }

    // 3. Hot/cool wind prescriptions and T_eff blend (`winds.f90:150-190`).
    let hot_on = ctrl.hot_wind_full_on_t;
    let cool_on = ctrl.cool_wind_full_on_t;
    let hot_w = if star.t_surf >= cool_on {
        eval_scheme_checked::<P>(
            ctrl.hot_wind_scheme,
            ctrl.dutch_wind_lowt_scheme,
            ctrl.scheme_eta(ctrl.hot_wind_scheme),
            star,
            other_wind,
        )?
    } else {
        0.0
    };
    let cool_w = if star.t_surf <= hot_on {
        let cool_scheme = if star.center_h1 < 0.01
            && star.center_he4 < ctrl.rgb_to_agb_wind_switch
        {
            ctrl.cool_wind_agb_scheme
        } else {
            ctrl.cool_wind_rgb_scheme
        };
        eval_scheme_checked::<P>(
            cool_scheme,
            ctrl.dutch_wind_lowt_scheme,
            ctrl.scheme_eta(cool_scheme),
            star,
            other_wind,
        )?
    } else {
        0.0
    };

    #[allow(clippy::float_cmp)]
    let wind_msun_yr = if star.t_surf >= hot_on {
        hot_w
    } else if star.t_surf <= cool_on {
        cool_w
    } else if hot_on == cool_on {
        0.5 * (hot_w + cool_w)
    } else {
        let beta = ((hot_on - star.t_surf) / (hot_on - cool_on)).min(1.0);
        let alfa = 1.0 - beta;
        alfa * hot_w + beta * cool_w
    };

    let wind_cgs = wind_msun_yr * M_SUN / YEAR;
    if wind_cgs > wind_mdot.abs() {
        using_wind_scheme = true;
        wind_mdot = wind_cgs;
    }

    // 4. Wind-scheme timestep ramp (`winds.f90:200-214`).
    if using_wind_scheme
        && star.dt > 0.0
        && star.dt < ctrl.mass_change_full_on_dt
    {
        if star.dt <= ctrl.mass_change_full_off_dt {
            return Ok(WindResult {
                mstar_dot: 0.0,
                super_eddington_mdot: sedd_mdot,
                using_wind_scheme,
            });
        }
        let alfa = (star.dt - ctrl.mass_change_full_off_dt)
            / (ctrl.mass_change_full_on_dt - ctrl.mass_change_full_off_dt);
        wind_mdot *= alfa;
    }

    let wind_mdot = apply_wind_post_gates(ctrl, star, wind_mdot);
    Ok(WindResult {
        mstar_dot: -wind_mdot,
        super_eddington_mdot: sedd_mdot,
        using_wind_scheme,
    })
}

/// [`eval_mdot_with`] under [`Exact`], the engine's policy.
///
/// # Errors
/// As [`eval_mdot_with`].
pub fn eval_mdot(
    ctrl: &WindControls,
    star: &WindStarInputs,
) -> Result<WindResult, StarError> {
    eval_mdot_with::<Exact>(ctrl, star)
}

/// What the rotational boost reads besides the wind and the star: MESA's
/// `s% v_div_v_crit_avg_surf` of the step's start (`set_surf_avg_rotation_info`
/// in the start-of-step report, `evolve.f90:1774`, `report.f90:211`) and the
/// previous step's rate `s% mstar_dot_old` (g s^-1, negative for loss; `0`
/// before the first step).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RotationalWindInputs {
    /// Mass-weighted surface `v_rot / v_crit` (`v_div_v_crit_avg_surf`).
    pub v_div_v_crit: f64,
    /// The previous step's `mstar_dot` (g s^-1).
    pub mstar_dot_old: f64,
}

/// MESA's rotational wind boost (`winds.f90:287-302, 412-476`; Heger,
/// Langer & Woosley 2000, section 2.6) on the rate `res` of
/// [`eval_mdot_with`], for a star whose rotation evolves. It acts on mass
/// loss when `min_wind > 0`, a wind scheme set the rate, or `v/v_crit >
/// 0.8` (`:287-293`): the rate is multiplied by `(1 - v/v_crit)^-power`
/// (`v/v_crit` floored at `1 - 1e-22`), capped at
/// `max_rotational_mdot_boost` and at `min(kh_fac M / t_KH, boost_fac *
/// rate)` with `t_KH = 0.75 G M^2 / (R L)` (`star_utils.f90:2890-2897`),
/// then at `max_mdot_jump_for_rotation` times the previous step's rate
/// when both are losses, then at `max_wind`. Returns the new `mstar_dot`
/// (g s^-1) and the boost (`s% rotational_mdot_boost`; `None` when it does
/// not act).
#[must_use]
pub fn rotation_enhancement_with<P: MathPolicy>(
    ctrl: &WindControls,
    star: &WindStarInputs,
    res: &WindResult,
    rot: RotationalWindInputs,
) -> (f64, Option<f64>) {
    let mstar_dot = res.mstar_dot;
    // `winds.f90:287-293`.
    if !(mstar_dot < 0.0
        && (ctrl.min_wind > 0.0
            || res.using_wind_scheme
            || rot.v_div_v_crit > 0.8))
    {
        return (mstar_dot, None);
    }
    // `:427-429`: rotation_flag is on here.
    if ctrl.mdot_omega_power <= 0.0 {
        return (mstar_dot, None);
    }
    let (m1, r1, l1) = (star.m_surf, star.r_surf, star.l_surf);
    let mut wind_mdot = -mstar_dot;
    // `eval_kh_timescale` (`star_utils.f90:2890-2897`).
    let kh = if l1 <= 0.0 {
        0.0
    } else {
        0.75 * star.cgrav_surf * m1 * m1 / (r1 * l1)
    };
    let wind_mdot_lim = (ctrl.rotational_mdot_kh_fac * m1 / kh)
        .min(wind_mdot * ctrl.rotational_mdot_boost_fac);
    let mut enhancement =
        P::pow((1.0 - rot.v_div_v_crit).max(1e-22), -ctrl.mdot_omega_power);
    if ctrl.max_rotational_mdot_boost > 0.0
        && enhancement > ctrl.max_rotational_mdot_boost
    {
        enhancement = ctrl.max_rotational_mdot_boost;
    }
    if wind_mdot * enhancement < wind_mdot_lim {
        wind_mdot *= enhancement;
    } else {
        enhancement = wind_mdot_lim / wind_mdot;
        wind_mdot = wind_mdot_lim;
    }
    // `:462-464`.
    let wind_mdot_prev = -rot.mstar_dot_old;
    if wind_mdot > 0.0 && wind_mdot_prev > 0.0 {
        wind_mdot =
            wind_mdot.min(ctrl.max_mdot_jump_for_rotation * wind_mdot_prev);
    }
    // `:467-471`.
    if wind_mdot >= 0.0 && ctrl.max_wind > 0.0 {
        let max_w = ctrl.max_wind * M_SUN / YEAR;
        if wind_mdot > max_w {
            wind_mdot = max_w;
        }
    }
    (-wind_mdot, Some(enhancement))
}

/// Downward inter-cell mass flux `F[0..=nz]` (`g`) from per-cell mass changes
/// `change_in_dm[0..nz]` (`dm_new - dm_old`, surface first), with
/// `F[nz] = 0.0` at the center and `F[0] = sum(change_in_dm)` at the surface
/// (`find_mass_flux`, `star/private/eps_mdot.f90:64-80`).
///
/// This is an `f64` mirror; MESA's full `calculate_eps_mdot` uses `real(qp)`
/// (`spyres_math::Quad`) and `AccurateReal` and is deferred until a quad/
/// accurate-sum API is chosen for `spyres-next-num`.
#[must_use]
pub fn find_mass_flux_f64(change_in_dm: &[f64]) -> Vec<f64> {
    let nz = change_in_dm.len();
    let mut flux = vec![0.0_f64; nz + 1];
    for k in (0..nz).rev() {
        flux[k] = flux[k + 1] + change_in_dm[k];
    }
    flux
}

#[cfg(test)]
mod other_wind_tests {
    use std::sync::Arc;

    use spyres_next_num::Exact;

    use super::{
        eval_mdot_with, eval_mdot_with_hook, WindControls, WindScheme,
        WindStarInputs, M_SUN, YEAR,
    };
    use crate::hooks::OtherWindRule;

    fn sample_star() -> WindStarInputs {
        WindStarInputs {
            l_surf: 1e38,
            m_surf: 2e33,
            r_surf: 7e10,
            t_surf: 3.0e4,
            cgrav_surf: crate::consts::G,
            surface_h1: 0.7,
            surface_he4: 0.28,
            z_surf: 0.02,
            center_h1: 0.5,
            center_he4: 0.48,
            prev_ledd: 1e40,
            starting_t_center: 3e7,
            dt: 1e12,
            star_mass_msun: 10.0,
            he_core_mass_msun: 0.0,
            co_core_mass_msun: 0.0,
        }
    }

    #[test]
    fn other_wind_requires_hook_and_uses_returned_rate() {
        let ctrl = WindControls {
            hot_wind_scheme: WindScheme::Other,
            cool_wind_rgb_scheme: WindScheme::Other,
            cool_wind_agb_scheme: WindScheme::Other,
            ..WindControls::default()
        };
        let star = sample_star();
        assert!(eval_mdot_with::<Exact>(&ctrl, &star).is_err());

        let rule: OtherWindRule = Arc::new(|_| Ok(Some(2.0e-6)));
        let res = eval_mdot_with_hook::<Exact>(&ctrl, &star, Some(&rule))
            .expect("other_wind ok");
        let expected = -2.0e-6 * M_SUN / YEAR;
        assert!(res.using_wind_scheme);
        assert!((res.mstar_dot - expected).abs() / expected.abs() < 1e-14);

        let none_rule: OtherWindRule = Arc::new(|_| Ok(None));
        assert!(eval_mdot_with_hook::<Exact>(&ctrl, &star, Some(&none_rule))
            .is_err());
    }
}
