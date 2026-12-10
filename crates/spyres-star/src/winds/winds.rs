// SPDX-License-Identifier: GPL-3.0-or-later
//! Stellar wind mass-loss prescriptions (`Reimers`, `Blocker`, `Vink`,
//! `Nieuwenhuijzen`, `DeJager`, `VanLoon`, `Bjorklund`, `Dutch`), super-Eddington
//! winds, Heger et al. (2000) rotational $\Omega/\Omega_{\mathrm{crit}}$ wind
//! enhancement, and control-driven `do_set_mdot` (`star/private/winds.f90`).

use spyres_const::{CLIGHT, FOUR_PI, L_SUN, M_SUN, R_SUN};

pub use crate::mesh::adjust_mass::{
    build_accreted_xa, compute_delta_m, do_adjust_mass, do_adjust_mass_step,
    do_adjust_mass_with_dt, get_xa_for_accretion,
};
pub(crate) use crate::winds::driver::do_set_mdot_live_phot_with_extras;
pub use crate::winds::driver::{
    do_set_mdot, do_set_mdot_with_extras, eval_rlo_wind,
    eval_super_eddington_wind, set_mdot,
};

/// Stellar wind mass-loss prescription (`cool_wind_RGB_scheme`,
/// `cool_wind_AGB_scheme`, and `hot_wind_scheme` in `winds.f90`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize,
)]
pub enum WindScheme {
    /// Zero wind mass loss (`""`).
    None,
    /// Reimers (1975) red-giant wind (`'Reimers'`).
    Reimers,
    /// Blöcker (1995) AGB superwind (`'Blocker'`).
    Blocker,
    /// Vink, de Koter & Lamers (2001) OB-star line-driven wind (`'Vink'`).
    Vink,
    /// Nieuwenhuijzen & de Jager (1990) empirical wind (`'Nieuwenhuijzen'`).
    Nieuwenhuijzen,
    /// de Jager, Nieuwenhuijzen & van der Hucht (1988) cool wind (`'de Jager'`).
    DeJager,
    /// van Loon et al. (2005) dust-driven supergiant/AGB wind (`'van Loon'`).
    VanLoon,
    /// Björklund et al. (2023) radiation-driven O-star wind (`'Bjorklund'`).
    Bjorklund,
    /// Composite Dutch wind (`'Dutch'`: Vink / Nugis-Lamers WR at high
    /// $T_{\mathrm{eff}}$ blended with cool wind below $10^4\,\mathrm{K}$).
    Dutch,
    /// User-supplied `other_wind` hook (`'other'`, `winds.f90:319`).
    Other,
}

impl WindScheme {
    /// Parses a MESA wind scheme name with Fortran string equality
    /// (case-sensitive, trailing blanks ignored) as in the
    /// `scheme == 'Dutch'` comparisons of `star/private/winds.f90:319-399`.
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

/// Low-$T_{\mathrm{eff}}$ prescription inside the composite [`WindScheme::Dutch`]
/// scheme (`Dutch_wind_lowT_scheme` in `star/private/winds.f90:574-593`).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Default,
    serde::Serialize,
    serde::Deserialize,
)]
pub enum DutchLowTScheme {
    /// de Jager et al. (1988) cool wind (`'de Jager'`, default).
    #[default]
    DeJager,
    /// van Loon et al. (2005) dust-driven wind (`'van Loon'`).
    VanLoon,
    /// Nieuwenhuijzen & de Jager (1990) wind (`'Nieuwenhuijzen'`).
    Nieuwenhuijzen,
    /// Any other `Dutch_wind_lowT_scheme` string: upstream prints
    /// `unknown value for Dutch_wind_lowT_scheme` and uses `w = 0`
    /// (`star/private/winds.f90:587-591`).
    Unknown,
}

impl DutchLowTScheme {
    /// Parses `Dutch_wind_lowT_scheme` with Fortran string equality
    /// (case-sensitive, trailing blanks ignored; `star/private/winds.f90:577-586`).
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

/// Evaluates the Reimers (1975) wind mass-loss rate $w$ in
/// $M_\odot\,\mathrm{yr}^{-1}$: the `wind = 4d-13*(L1*R1/M1)/(Lsun*Rsun/Msun)`
/// base of `star/private/winds.f90:323` times `Reimers_scaling_factor`
/// (`star/private/winds.f90:363`). No input guards: upstream evaluates the
/// formula unconditionally.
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

/// Evaluates the Blöcker (1995) wind mass-loss rate $w$ in
/// $M_\odot\,\mathrm{yr}^{-1}$ (`eval_blocker_wind` in
/// `star/private/winds.f90:556-561`: `w = w*Blocker_scaling_factor*4.83d-9*
/// pow(M1/Msun,-2.1d0)*pow(L1/Lsun,2.7d0)` applied to the unscaled Reimers
/// base `w`).
#[must_use]
#[inline]
pub fn eval_blocker_wind(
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
        * spyres_math::pow(m_surf / M_SUN, -2.1)
        * spyres_math::pow(l_surf / L_SUN, 2.7)
}

/// Evaluates the Vink, de Koter & Lamers (2001) line-driven hot-star wind rate
/// $w$ in $M_\odot\,\mathrm{yr}^{-1}$ (`eval_Vink_wind` in
/// `star/private/winds.f90:500-553`, times `Vink_scaling_factor` per
/// `star/private/winds.f90:376`; `Zsolar = 0.019d0` per
/// `star/private/winds.f90:69`).
#[must_use]
pub fn eval_vink_wind(
    l_surf: f64,
    m_surf: f64,
    t_surf: f64,
    z_surf: f64,
    eta: f64,
) -> f64 {
    const Z_SOLAR: f64 = 0.019;
    // `star/private/winds.f90:504-516`
    let alfa = if t_surf > 27_500.0 {
        1.0
    } else if t_surf < 22_500.0 {
        0.0
    } else {
        let teff_jump = 1.0e3
            * (61.2
                + 2.59
                    * (-13.636 + 0.889 * spyres_math::log10(z_surf / Z_SOLAR)));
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
        let vinf_div_vesc = 2.6 * spyres_math::pow(z_surf / Z_SOLAR, 0.13);
        let log_mdot = -6.697
            + 2.194 * spyres_math::log10(l_surf / L_SUN / 1.0e5)
            - 1.313 * spyres_math::log10(m_surf / M_SUN / 30.0)
            - 1.226 * spyres_math::log10(vinf_div_vesc / 2.0)
            + 0.933 * spyres_math::log10(t_surf / 4.0e4)
            - 10.92 * spyres_math::pow2(spyres_math::log10(t_surf / 4.0e4))
            + 0.85 * spyres_math::log10(z_surf / Z_SOLAR);
        spyres_math::exp10(log_mdot)
    } else {
        0.0
    };

    // `star/private/winds.f90:534-547`
    let w2 = if alfa < 1.0 {
        let vinf_div_vesc = 1.3 * spyres_math::pow(z_surf / Z_SOLAR, 0.13);
        let log_mdot = -6.688
            + 2.210 * spyres_math::log10(l_surf / L_SUN / 1.0e5)
            - 1.339 * spyres_math::log10(m_surf / M_SUN / 30.0)
            - 1.601 * spyres_math::log10(vinf_div_vesc / 2.0)
            + 1.07 * spyres_math::log10(t_surf / 2.0e4)
            + 0.85 * spyres_math::log10(z_surf / Z_SOLAR);
        spyres_math::exp10(log_mdot)
    } else {
        0.0
    };

    // `star/private/winds.f90:549`
    (alfa * w1 + (1.0 - alfa) * w2) * eta
}

/// Evaluates the Björklund et al. (2023) radiation-driven O-star wind rate $w$
/// in $M_\odot\,\mathrm{yr}^{-1}$ (`eval_Bjorklund_wind` in
/// `star/private/winds.f90:479-495`, times `Bjorklund_scaling_factor` per
/// `star/private/winds.f90:395`).
#[must_use]
pub fn eval_bjorklund_wind(
    l_surf: f64,
    m_surf: f64,
    t_surf: f64,
    z_surf: f64,
    cgrav_surf: f64,
    eta: f64,
) -> f64 {
    const Z_BJORK: f64 = 0.014;
    // `star/private/winds.f90:485`
    let m_eff = m_surf
        * (1.0 - 0.34 * l_surf / (FOUR_PI * CLIGHT * cgrav_surf * m_surf));
    // `star/private/winds.f90:488-493`
    let log_w = -5.52 + 2.39 * spyres_math::log10(l_surf / (1.0e6 * L_SUN))
        - 1.48 * spyres_math::log10(m_eff / (4.5e1 * M_SUN))
        + 2.12 * spyres_math::log10(t_surf / 4.5e4)
        + (0.75 - 1.87 * spyres_math::log10(t_surf / 4.5e4))
            * spyres_math::log10(z_surf / Z_BJORK);
    eta * spyres_math::exp10(log_w)
}

/// Evaluates the Nieuwenhuijzen & de Jager (1990) wind rate $w$ in
/// $M_\odot\,\mathrm{yr}^{-1}$ (`eval_Nieuwenhuijzen_wind` in
/// `star/private/winds.f90:619-632`, times `Nieuwenhuijzen_scaling_factor`
/// per `star/private/winds.f90:391`).
#[must_use]
#[inline]
pub fn eval_nieuwenhuijzen_wind(
    l_surf: f64,
    m_surf: f64,
    r_surf: f64,
    eta: f64,
) -> f64 {
    let log_w = -14.02
        + 1.24 * spyres_math::log10(l_surf / L_SUN)
        + 0.16 * spyres_math::log10(m_surf / M_SUN)
        + 0.81 * spyres_math::log10(r_surf / R_SUN);
    eta * spyres_math::exp10(log_w)
}

/// Evaluates the de Jager et al. (1988) wind rate $w$ in
/// $M_\odot\,\mathrm{yr}^{-1}$ (`eval_de_Jager_wind` in
/// `star/private/winds.f90:596-606`, times `de_Jager_scaling_factor` per
/// `star/private/winds.f90:383`).
#[must_use]
#[inline]
pub fn eval_de_jager_wind(l_surf: f64, t_surf: f64, eta: f64) -> f64 {
    let log_w = 1.769 * spyres_math::log10(l_surf / L_SUN)
        - 1.676 * spyres_math::log10(t_surf)
        - 8.158;
    eta * spyres_math::exp10(log_w)
}

/// Evaluates the van Loon et al. (2005) wind rate $w$ in
/// $M_\odot\,\mathrm{yr}^{-1}$ (`eval_van_Loon_wind` in
/// `star/private/winds.f90:609-616`, times `van_Loon_scaling_factor` per
/// `star/private/winds.f90:387`).
#[must_use]
#[inline]
pub fn eval_van_loon_wind(l_surf: f64, t_surf: f64, eta: f64) -> f64 {
    let log_w = -5.65 + 1.05 * spyres_math::log10(l_surf / (1.0e4 * L_SUN))
        - 6.3 * spyres_math::log10(t_surf / 3.5e3);
    eta * spyres_math::exp10(log_w)
}

/// Evaluates the Nugis & Lamers (2000) Wolf-Rayet wind mass-loss rate $w$ in
/// $M_\odot\,\mathrm{yr}^{-1}$ (`eval_highT_Dutch` in
/// `star/private/winds.f90:567-568`):
/// $$w_{\mathrm{NL}} = \eta \times 10^{-11}\,(L/L_\odot)^{1.29}\,Y^{1.7}\,\sqrt{Z}.$$
#[must_use]
#[inline]
pub fn eval_nugis_lamers_wind(
    l_surf: f64,
    y_surf: f64,
    z_surf: f64,
    eta: f64,
) -> f64 {
    1.0e-11
        * spyres_math::pow(l_surf / L_SUN, 1.29)
        * spyres_math::pow(y_surf, 1.7)
        * z_surf.sqrt()
        * eta
}

/// Evaluates the composite Dutch wind rate $w$ in $M_\odot\,\mathrm{yr}^{-1}$
/// (`star/private/winds.f90:342-356` with `eval_highT_Dutch` and
/// `eval_lowT_Dutch` at `star/private/winds.f90:564-593`); `eta` is
/// `Dutch_scaling_factor`.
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
    // `star/private/winds.f90:564-571`
    let eval_high = || {
        if x_surf < 0.4 {
            1.0e-11
                * spyres_math::pow(l_surf / L_SUN, 1.29)
                * spyres_math::pow(y_surf, 1.7)
                * z_surf.sqrt()
        } else {
            eval_vink_wind(l_surf, m_surf, t_surf, z_surf, 1.0)
        }
    };
    // `star/private/winds.f90:574-593`
    let eval_low = || match low_t_scheme {
        DutchLowTScheme::DeJager => eval_de_jager_wind(l_surf, t_surf, 1.0),
        DutchLowTScheme::VanLoon => eval_van_loon_wind(l_surf, t_surf, 1.0),
        DutchLowTScheme::Nieuwenhuijzen => {
            eval_nieuwenhuijzen_wind(l_surf, m_surf, r_surf, 1.0)
        }
        DutchLowTScheme::Unknown => 0.0,
    };
    // `star/private/winds.f90:342-356`
    let (t_high, t_low) = (11_000.0, 10_000.0);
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_scheme_rate(
    scheme: WindScheme,
    dutch_low_t: DutchLowTScheme,
    l1: f64,
    m1: f64,
    r1: f64,
    t1: f64,
    x: f64,
    y: f64,
    z: f64,
    cgrav: f64,
    eta: f64,
) -> f64 {
    match scheme {
        WindScheme::None | WindScheme::Other => 0.0,
        WindScheme::Reimers => eval_reimers_wind(l1, m1, r1, eta),
        WindScheme::Blocker => eval_blocker_wind(l1, m1, r1, eta),
        WindScheme::Vink => eval_vink_wind(l1, m1, t1, z, eta),
        WindScheme::Nieuwenhuijzen => eval_nieuwenhuijzen_wind(l1, m1, r1, eta),
        WindScheme::DeJager => eval_de_jager_wind(l1, t1, eta),
        WindScheme::VanLoon => eval_van_loon_wind(l1, t1, eta),
        WindScheme::Bjorklund => eval_bjorklund_wind(l1, m1, t1, z, cgrav, eta),
        WindScheme::Dutch => {
            eval_dutch_wind(l1, m1, r1, t1, x, y, z, dutch_low_t, eta)
        }
    }
}
