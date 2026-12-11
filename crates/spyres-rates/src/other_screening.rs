// SPDX-License-Identifier: GPL-3.0-or-later
//! User-supplied plasma screening (`other_screening`): the `Screen_Info`
//! context (`rates/public/rates_def.f90:722-752`), its setup
//! (`do_screen_set_context`, `rates/private/screen.f90:29-102`), and the hook
//! that replaces the built-in screening formula when installed
//! (`rates/public/rates_lib.f90:632-633, 837-838`).

use std::fmt;

use spyres_const::{AMU, PI4};

use crate::types::{RatesError, ScreenEval, ScreeningMode};

/// Temperature, density and composition context shared by every reaction's
/// screening evaluation at one cell (`type Screen_Info`,
/// `rates/public/rates_def.f90:722-752`). Temperatures in K, densities in
/// $\mathrm{g\,cm^{-3}}$; the `d*dt` and `d*dd` fields are partials with
/// respect to temperature and density.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ScreenInfo {
    /// Temperature $T$ ($\mathrm{K}$).
    pub temp: f64,
    /// Mass density $\rho$ ($\mathrm{g\,cm^{-3}}$).
    pub den: f64,
    /// $\log_{10}(T / \mathrm{K})$.
    pub log_t: f64,
    /// $\log_{10}(\rho / (\mathrm{g\,cm^{-3}}))$.
    pub log_rho: f64,
    /// Mean ion charge $\bar{Z}$.
    pub zbar: f64,
    /// Mean ion mass number $\bar{A}$.
    pub abar: f64,
    /// Mean squared ion charge $\langle Z^2 \rangle$.
    pub z2bar: f64,
    /// Cube root of mean ion charge $\bar{Z}^{1/3}$.
    pub zbar13: f64,
    /// Mean $Z^{1.58}$ weighted by mass number, $\bar{A} \sum_j Y_j Z_j^{1.58}$.
    pub z1pt58bar: f64,
    /// Total molar ion abundance $Y_{\mathrm{tot}} = 1 / \bar{A}$ ($\mathrm{mol\,g^{-1}}$).
    pub ytot: f64,
    /// Effective molar density factor $\rho Y_{\mathrm{tot}}$ ($\mathrm{mol\,cm^{-3}}$).
    pub rr: f64,
    /// Inverse temperature $1 / T$ ($\mathrm{K^{-1}}$).
    pub tempi: f64,
    /// Temperature derivative $\partial(1/T)/\partial T = -1/T^2$ ($\mathrm{K^{-2}}$).
    pub dtempi: f64,
    /// Inverse density $1 / \rho$ ($\mathrm{cm^3\,g^{-1}}$).
    pub deni: f64,
    /// Debye-Huckel ion-electron parameter $[(\rho / \bar{A} T)(\langle Z^2 \rangle + \bar{Z})]^{1/2}$.
    pub pp: f64,
    /// Partial derivative $\partial \mathrm{pp} / \partial T$.
    pub dppdt: f64,
    /// Partial derivative $\partial \mathrm{pp} / \partial \rho$.
    pub dppdd: f64,
    /// Dimensionless weak-screening parameter $q \lambda_0$.
    pub qlam0z: f64,
    /// Partial derivative $\partial(\mathrm{qlam0z}) / \partial T$.
    pub qlam0zdt: f64,
    /// Partial derivative $\partial(\mathrm{qlam0z}) / \partial \rho$.
    pub qlam0zdd: f64,
    /// Salpeter temperature factor proportional to $T^{-1/3}$.
    pub taufac: f64,
    /// Partial derivative $\partial \mathrm{taufac} / \partial T$.
    pub taufacdt: f64,
    /// Cube root of electron number factor $(\rho \bar{Z} / \bar{A})^{1/3}$.
    pub xni: f64,
    /// Partial derivative $\partial \mathrm{xni} / \partial \rho$.
    pub dxnidd: f64,
    /// Electron Coulomb coupling prefactor $2.27493 \times 10^5\, \mathrm{xni} / T$.
    pub aa: f64,
    /// Partial derivative $\partial \mathrm{aa} / \partial T$.
    pub daadt: f64,
    /// Partial derivative $\partial \mathrm{aa} / \partial \rho$.
    pub daadd: f64,
    /// Total ion number density $\rho / (N_{\mathrm{A}}^{-1} \bar{A})$ ($\mathrm{cm^{-3}}$).
    pub ntot: f64,
    /// Mean inter-electron sphere radius $a_e = [3 / (4 \pi \bar{Z} n_{\mathrm{tot}})]^{1/3}$ ($\mathrm{cm}$).
    pub a_e: f64,
}

impl ScreenInfo {
    /// Fills the context from the cell state (`do_screen_set_context`,
    /// `rates/private/screen.f90:57-100`), in upstream's order of operations.
    ///
    /// Upstream returns before writing anything when
    /// `screening_mode == no_screening` or `zbar == 0`
    /// (`rates/private/screen.f90:55`), leaving the context unset; callers
    /// must not read it in that case, so this function returns `None` there.
    ///
    /// Args: `y` and `iso_z158` are per-isotope molar abundances
    /// $Y_j = X_j / A_j$ and $Z_j^{1.58}$, each of length `num_isos`.
    #[must_use]
    #[allow(clippy::too_many_arguments, clippy::similar_names)]
    pub fn set_context(
        temp: f64,
        den: f64,
        log_t: f64,
        log_rho: f64,
        zbar: f64,
        abar: f64,
        z2bar: f64,
        screening_mode_is_none: bool,
        y: &[f64],
        iso_z158: &[f64],
    ) -> Option<Self> {
        use spyres_math::{
            f_add_mesa as fa, f_div_mesa as fd, f_mul_mesa as fm,
        };
        const X13: f64 = 1.0 / 3.0;
        const CO2: f64 = X13 * 4.248_719e3;
        if screening_mode_is_none || zbar == 0.0 {
            return None;
        }
        // Operand order (destination first) and offsets from `screen.o`
        // `do_screen_set_context`, so created and meeting `NaN`s carry the
        // x86 bits on every host (#1606).
        let ytot = fd(1.0, abar); // :b7
        let rr = fm(den, ytot); // :e9
        let tempi = fd(1.0, temp); // :e5
        let dtempi = -fm(tempi, tempi); // :108, :10c
        let deni = fd(1.0, den); // :fc
        let mut qq = 0.0;
        for (&z158, &yj) in iso_z158.iter().zip(y) {
            if z158 == 0.0 {
                continue;
            }
            qq = fa(qq, fm(z158, yj)); // :15d, :167
        }
        let z1pt58bar = fm(qq, abar); // :188
        let zbar13 = spyres_math::pow(zbar, 1.0 / 3.0);

        let pp = spyres_math::f_sqrt_mesa(spyres_math::f_mul_mesa(
            spyres_math::f_mul_mesa(rr, tempi),
            spyres_math::f_add_mesa(z2bar, zbar),
        ));
        let qq = spyres_math::f_mul_mesa(
            spyres_math::f_div_mesa(0.5, pp),
            spyres_math::f_add_mesa(z2bar, zbar),
        );
        let dppdt = fm(fm(rr, qq), dtempi); // :25e, :277
        let dppdd = fm(fm(ytot, qq), tempi); // :269, :27c

        let tempi_q = fm(tempi, 1.88e8); // :272
        let qlam0z = fm(pp, tempi_q); // :281
        let qlam0zdt = fm(fa(fm(pp, dtempi), fm(dppdt, tempi)), 1.88e8); // :24c, :28b, :2ac, :2b1
        let qlam0zdd = fm(dppdd, tempi_q); // :29a

        let taufac = fm(spyres_math::pow(tempi, X13), CO2); // :2c2, :2d1
        let taufacdt = -fm(fm(X13, taufac), tempi); // :303, :30e, :312

        let qq = fm(rr, zbar); // :2fe
        let xni = spyres_math::pow(qq, X13);
        let dxnidd = fm(fm(X13, xni), deni); // :370, :382

        let tempi_a = fm(tempi, 2.27493e5); // :37e
        let aa = fm(xni, tempi_a); // :3a9
        let daadt = fm(fm(dtempi, 2.27493e5), xni); // :388, :3b5
        let daadd = fm(dxnidd, tempi_a); // :3a0

        let ntot = fd(den, fm(abar, AMU)); // :32a, :37a
        let a_e = spyres_math::pow(fd(3.0, fm(fm(zbar, PI4), ntot)), X13); // :368, :3c5, :3d4
        Some(Self {
            temp,
            den,
            log_t,
            log_rho,
            zbar,
            abar,
            z2bar,
            zbar13,
            z1pt58bar,
            ytot,
            rr,
            tempi,
            dtempi,
            deni,
            pp,
            dppdt,
            dppdd,
            qlam0z,
            qlam0zdt,
            qlam0zdd,
            taufac,
            taufacdt,
            xni,
            dxnidd,
            aa,
            daadt,
            daadd,
            ntot,
            a_e,
        })
    }
}

/// User-defined screening factor for one reacting pair
/// (`other_screening_interface`, `rates/public/rates_def.f90:756-768`).
///
/// Installed through a star's `other_screening` with
/// `use_other_screening = .true.` (`star/private/net.f90:79-82`); when
/// installed it replaces the `screening_mode` formula for every pair
/// (`screening_option`, `rates/public/rates_lib.f90:632-633`).
pub trait OtherScreening: Send + Sync {
    /// Returns the screening factor and its temperature and density partials
    /// for reactants with charges `z1`, `z2` and mass numbers `a1`, `a2`.
    ///
    /// # Errors
    /// A non-zero upstream `ierr`, reported as [`RatesError`].
    fn other_screening(
        &self,
        sc: &ScreenInfo,
        z1: f64,
        z2: f64,
        a1: f64,
        a2: f64,
    ) -> Result<ScreenEval, RatesError>;

    /// Whether the hook may be called concurrently by a caller that
    /// evaluates cells in parallel. A caller evaluates cells one at a time on
    /// its own thread for a hook returning `false`; cells are independent,
    /// so results are unchanged.
    fn parallel_safe(&self) -> bool {
        true
    }
}

/// The screening a network evaluation uses: the `screening_mode` formula, or
/// the installed [`OtherScreening`] hook, which takes precedence exactly as
/// `associated(rates_other_screening)` does in `screening_option`
/// (`rates/public/rates_lib.f90:632-633`).
#[derive(Clone, Copy)]
pub struct Screening<'a> {
    /// Built-in formula used when no hook is installed.
    pub mode: ScreeningMode,
    /// Installed `other_screening` hook, if any.
    pub other: Option<&'a dyn OtherScreening>,
}

impl<'a> Screening<'a> {
    /// Screening by `mode`, replaced by `other` when it is `Some`.
    #[must_use]
    pub const fn new(
        mode: ScreeningMode,
        other: Option<&'a dyn OtherScreening>,
    ) -> Self {
        Self { mode, other }
    }

    /// Whether the context `Screen_Info` is left unset for this screening
    /// (`screening_mode == no_screening` at
    /// `rates/private/screen.f90:55`; the `other_screening` mode is not
    /// `no_screening`).
    #[must_use]
    pub fn is_no_screening(&self) -> bool {
        self.other.is_none() && self.mode == ScreeningMode::NoScreening
    }
}

impl From<ScreeningMode> for Screening<'_> {
    fn from(mode: ScreeningMode) -> Self {
        Self { mode, other: None }
    }
}

impl fmt::Debug for Screening<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Screening")
            .field("mode", &self.mode)
            .field("other", &self.other.map(|_| "other_screening"))
            .finish()
    }
}
