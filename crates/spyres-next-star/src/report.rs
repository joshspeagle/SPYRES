// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's report quantities that stop conditions and case hooks read
//! (`star/private/report.f90`), each formed only when asked (`#2225`).
//!
//! MESA forms these in `do_report` after every step, whether anything reads
//! them or not. Here [`Report`] holds borrowed inputs of the accepted state
//! and forms a quantity on the first call of its method, so a run whose
//! stops and hooks read none of them pays nothing. Every quantity follows
//! MESA's definition and order of operations, cited at its method; the
//! history columns of [`crate::run::HistoryRow`] are not changed by this
//! module (its `center_h1` is the central cell's, not MESA's
//! `center_avg_x`).

use std::cell::OnceCell;

use spyres_next_engine::micro::NUM_EPS_CATEGORIES;
use spyres_next_engine::state::State;
use spyres_next_num::{Exact, MathPolicy};

use crate::consts::{AVO, BOLTZM, LN10, L_SUN, M_SUN, PI, Q_ELECTRON};
use crate::error::ToyError as StarError;
use crate::mixinfo::MixTable;
use crate::mlt::MixClass;
use crate::physics::face_masses;
use crate::species::Species;

/// MESA's `ipp`, `icno`, `i3alf`, `i_burn_ne`, `i_burn_si`, `icc`, `ico`,
/// and `ioo` (`chem/public/chem_def.f90:422-435`), as 0-based category
/// indices of the network output.
const IPP: usize = 0;
const ICNO: usize = 1;
const I3ALF: usize = 2;
const I_BURN_NE: usize = 6;
const I_BURN_SI: usize = 9;
const ICC: usize = 16;
const ICO: usize = 17;
const IOO: usize = 18;

/// Subset of MESA's `phase_of_evolution` states used by `stop_at_phase_*`
/// (`star_utils.f90:2910-2969`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvolutionPhase {
    /// `phase_starting` (`doing_first_model_of_run`, `star_utils.f90:2919-2920`).
    Starting,
    /// Any phase other than the burning/TP-AGB phases below.
    Other,
    /// `phase_TP_AGB`.
    TpAgb,
    /// `phase_C_Burn`.
    CBurn,
    /// `phase_Ne_Burn`.
    NeBurn,
    /// `phase_O_Burn`.
    OBurn,
    /// `phase_Si_Burn`.
    SiBurn,
}

/// Returns whether any contiguous `MixClass::Convective` region qualifies as
/// a helium-burning convective region (`mix_info.f90:700-733`), respecting the
/// priority of `burn_z` over `burn_he`.
#[must_use]
pub fn any_burn_he_conv_region(
    state: &State,
    species: &Species,
    classes: &[MixClass],
    burn: &crate::mixinfo::BurnRegions,
) -> bool {
    let nz = state.n_zones();
    if nz < 2 || classes.len() != nz {
        return false;
    }
    let h1 = species.index("h1");
    let he4 = species.index("he4");
    let mut in_region = false;
    let mut k_bot = 0_usize;
    let check_region = |k_top: usize, k_bot: usize| -> bool {
        let mut max_log_t = f64::NEG_INFINITY;
        let mut max_x = 0.0_f64;
        let mut max_y = 0.0_f64;
        for kk in k_top..=(k_bot + 1).min(nz - 1) {
            let lt = state.ln_t[kk] / LN10;
            if lt > max_log_t {
                max_log_t = lt;
            }
            if let Some(j) = h1 {
                let xv = state.x.get(j, kk);
                if xv > max_x {
                    max_x = xv;
                }
            }
            if let Some(j) = he4 {
                let yv = state.x.get(j, kk);
                if yv > max_y {
                    max_y = yv;
                }
            }
        }
        if max_log_t > burn.z_log_t && max_y < burn.max_y_for_z {
            false
        } else {
            max_log_t > burn.he_log_t && max_x < burn.max_x_for_he
        }
    };
    for k in (1..nz).rev() {
        if in_region {
            if classes[k] != MixClass::Convective {
                if check_region(k, k_bot) {
                    return true;
                }
                in_region = false;
            }
        } else if classes[k] == MixClass::Convective {
            k_bot = k + 1;
            in_region = true;
        }
    }
    in_region && check_region(0, k_bot)
}

/// Mass numbers at which a dominant species marks a core
/// (`report.f90:1036-1041`).
const A_MAX_FE: f64 = 47.0;
const A_MAX_CO: f64 = 16.0;
const A_MAX_HE: f64 = 4.0;
/// MESA default `neutron_rich_core_boundary_Ye_max` (`controls.defaults`).
const NEUTRON_RICH_CORE_BOUNDARY_YE_MAX: f64 = 0.48;

/// The controls the report reads, with MESA's defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReportControls {
    /// `center_avg_value_dq` (`controls.defaults:837`).
    pub center_avg_value_dq: f64,
    /// `surface_avg_abundance_dq` (`controls.defaults:847`).
    pub surface_avg_abundance_dq: f64,
    /// `he_core_boundary_h1_fraction` (`controls.defaults:872`); negative:
    /// the boundary is where the dominant species first has `A >= 4`.
    pub he_core_boundary_h1_fraction: f64,
    /// `co_core_boundary_he4_fraction` (`controls.defaults:884`).
    pub co_core_boundary_he4_fraction: f64,
    /// `fe_core_boundary_si28_fraction` (`controls.defaults:909`); read
    /// because finding the iron core ends the core search
    /// (`report.f90:1103`, `1118`).
    pub fe_core_boundary_si28_fraction: f64,
    /// `min_boundary_fraction` (`controls.defaults:929`).
    pub min_boundary_fraction: f64,
    /// `eps_nuc_factor` (`controls.defaults:8200`); zero sets the burning
    /// powers to zero (`report.f90:76-82`).
    pub eps_nuc_factor: f64,
    /// `fe_core_infall_mass` (Msun, `controls.defaults:1812`): the mass
    /// inside the iron core that must be falling in before
    /// `fe_core_infall` is set (`report.f90:411`, `415`).
    pub fe_core_infall_mass: f64,
    /// `report_max_infall_inside_fe_core` (`controls.defaults:1794`): the
    /// fastest infall inside the iron core (`true`) or anywhere
    /// (`report.f90:410-418`).
    pub report_max_infall_inside_fe_core: bool,
}

impl Default for ReportControls {
    fn default() -> Self {
        Self {
            center_avg_value_dq: 1e-8,
            surface_avg_abundance_dq: 1e-8,
            he_core_boundary_h1_fraction: 0.1,
            co_core_boundary_he4_fraction: 0.1,
            fe_core_boundary_si28_fraction: 0.1,
            min_boundary_fraction: 0.1,
            eps_nuc_factor: 1.0,
            fe_core_infall_mass: 0.1,
            report_max_infall_inside_fe_core: true,
        }
    }
}

/// He, CO and Fe core masses (Msun) of one core search.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Cores {
    he: f64,
    co: f64,
    fe: f64,
}

/// Report quantities of one state, each formed on first use.
#[derive(Debug)]
pub struct Report<'a> {
    state: &'a State,
    species: &'a Species,
    eps_cats: &'a [f64],
    ctl: ReportControls,
    cgrav_surf: f64,
    /// MESA's `q` and `dq` of each cell, surface first.
    q_dq: OnceCell<(Vec<f64>, Vec<f64>)>,
    cores: OnceCell<Result<Cores, String>>,
}

impl<'a> Report<'a> {
    /// The report controls this report was built with.
    #[must_use]
    pub const fn controls(&self) -> &ReportControls {
        &self.ctl
    }

    /// The report of `state` (species `species`), with `eps_cats` the
    /// network's category powers of that state (erg g^-1 s^-1,
    /// `NUM_EPS_CATEGORIES` per cell, cell-major; may be empty when no
    /// burning power is asked) and the controls `ctl`.
    #[must_use]
    pub fn new(
        state: &'a State,
        species: &'a Species,
        eps_cats: &'a [f64],
        ctl: ReportControls,
    ) -> Self {
        Self {
            state,
            species,
            eps_cats,
            ctl,
            cgrav_surf: crate::consts::G,
            q_dq: OnceCell::new(),
            cores: OnceCell::new(),
        }
    }

    /// Sets the surface gravitational constant `cgrav(1)` (cm^3 g^-1 s^-2;
    /// defaults to [`crate::consts::G`]).
    #[must_use]
    pub fn with_cgrav_surf(mut self, cgrav_surf: f64) -> Self {
        self.cgrav_surf = cgrav_surf;
        self
    }

    /// MESA's `q` (mass inside the outer face over `xmstar`) and `dq`
    /// (`dm / xmstar`) of each cell, surface first.
    fn q_dq(&self) -> &(Vec<f64>, Vec<f64>) {
        self.q_dq.get_or_init(|| {
            let m = face_masses(&self.state.dm);
            let xmstar = m[0];
            (
                m.iter().map(|v| v / xmstar).collect(),
                self.state.dm.iter().map(|v| v / xmstar).collect(),
            )
        })
    }

    /// MESA's `q` of each cell, surface first: the mass inside its outer
    /// face over the star's mass.
    #[must_use]
    pub fn q(&self) -> &[f64] {
        &self.q_dq().0
    }

    /// MESA's `dq` of each cell, surface first: its mass over the star's.
    #[must_use]
    pub fn dq(&self) -> &[f64] {
        &self.q_dq().1
    }

    /// MESA's `mstar` (g): the mass of the cells plus the mass inside the
    /// inner face (`M_center`).
    #[must_use]
    pub fn mstar(&self) -> f64 {
        face_masses(&self.state.dm).first().copied().unwrap_or(0.0)
            + self.state.inner.m
    }

    /// MESA's `get_remnant_mass` (`Msun`, `star_utils.f90:1918-1921`):
    /// total mass minus unbound ejecta mass above the local escape speed.
    #[must_use]
    pub fn remnant_mass(&self) -> f64 {
        (self.mstar() - ejecta_mass_g(self.state, self.cgrav_surf)) / M_SUN
    }

    /// MESA's `surface_avg_x` of species `sp` (`None`: not in the network,
    /// zero): the `dq`-weighted mean from the surface inward over the
    /// first cells whose `dq` reaches `surface_avg_abundance_dq`
    /// (`star_utils.f90:3611-3629`).
    #[must_use]
    pub fn surface_avg_x(&self, sp: Option<usize>) -> f64 {
        let Some(j) = sp else { return 0.0 };
        let (_, dq) = self.q_dq();
        let (mut sum_x, mut sum_dq) = (0.0, 0.0);
        for (k, &d) in dq.iter().enumerate() {
            sum_x += self.state.x.get(j, k) * d;
            sum_dq += d;
            if sum_dq >= self.ctl.surface_avg_abundance_dq {
                break;
            }
        }
        sum_x / sum_dq
    }

    /// `L_surf` (Lsun): `L(1)/Lsun` (`star_utils.f90:1111-1118`).
    #[must_use]
    pub fn l_surf(&self) -> f64 {
        self.state.lum[0] / L_SUN
    }

    /// `L_by_category(cat)` (Lsun): `dot_product(dm, eps_nuc_categories
    /// (cat,:))/Lsun` (`report.f90:62-64`).
    fn l_by_category(&self, cat: usize) -> Result<f64, StarError> {
        let nz = self.state.n_zones();
        if self.eps_cats.len() != NUM_EPS_CATEGORIES * nz {
            return Err(StarError::Model(format!(
                "the report needs the network's category powers: {} values \
                 for {nz} cells",
                self.eps_cats.len()
            )));
        }
        let mut s = 0.0;
        for k in 0..nz {
            s += self.state.dm[k] * self.eps_cats[k * NUM_EPS_CATEGORIES + cat];
        }
        Ok(s / L_SUN)
    }

    /// `power_h_burn` (Lsun): `L_by_category(ipp) + L_by_category(icno)`,
    /// zero when `eps_nuc_factor == 0` (`report.f90:76-99`).
    ///
    /// # Errors
    /// When the network's category powers were not given.
    pub fn power_h_burn(&self) -> Result<f64, StarError> {
        #[allow(clippy::float_cmp)]
        if self.ctl.eps_nuc_factor == 0.0 {
            return Ok(0.0);
        }
        Ok(self.l_by_category(IPP)? + self.l_by_category(ICNO)?)
    }

    /// `power_he_burn` (Lsun): `L_by_category(i3alf)`, zero when
    /// `eps_nuc_factor == 0` (`report.f90:76-100`).
    ///
    /// # Errors
    /// When the network's category powers were not given.
    pub fn power_he_burn(&self) -> Result<f64, StarError> {
        #[allow(clippy::float_cmp)]
        if self.ctl.eps_nuc_factor == 0.0 {
            return Ok(0.0);
        }
        self.l_by_category(I3ALF)
    }

    /// MESA's `phase_of_evolution` classification for the `stop_at_phase_*`
    /// controls (`star_utils.f90:2910-2969`).
    ///
    /// # Errors
    /// When burning categories or core masses cannot be measured.
    pub fn phase_of_evolution(
        &self,
        has_burn_he_conv_region: bool,
    ) -> Result<EvolutionPhase, StarError> {
        // Cooling white dwarf guard (`photosphere_logg > 6`, `:2938`).
        if let (Some(&ln_r0), m_tot) =
            (self.state.ln_r.first(), self.state.dm.iter().sum::<f64>())
        {
            let r0 = spyres_math::exp(ln_r0);
            if r0 > 0.0 && m_tot > 0.0 {
                let g = self.cgrav_surf * m_tot / (r0 * r0);
                if g > 0.0 && spyres_math::log10(g) > 6.0 {
                    return Ok(EvolutionPhase::Other);
                }
            }
        }
        let center_he4 = match self.species.index("he4") {
            Some(j) => self.center_avg_x(Some(j)),
            None => 1.0e99,
        };
        #[allow(clippy::float_cmp)]
        let scale = if self.ctl.eps_nuc_factor == 0.0 {
            0.0
        } else {
            1.0
        };
        let l_si = scale * self.l_by_category(I_BURN_SI)?;
        let l_o =
            scale * (self.l_by_category(IOO)? + self.l_by_category(ICO)?);
        let l_ne = scale * self.l_by_category(I_BURN_NE)?;
        let l_c = scale * self.l_by_category(ICC)?;
        if l_si > 1.0e2 {
            Ok(EvolutionPhase::SiBurn)
        } else if l_o > 1.0e2 && center_he4 < 1.0e-4 {
            Ok(EvolutionPhase::OBurn)
        } else if l_ne > 1.0e2 && center_he4 < 1.0e-4 {
            Ok(EvolutionPhase::NeBurn)
        } else if l_c > 1.0e2 && center_he4 < 1.0e-4 {
            Ok(EvolutionPhase::CBurn)
        } else if center_he4 < 1.0e-4
            && self.he_core_mass()? - self.co_core_mass()? <= 0.1
            && has_burn_he_conv_region
        {
            Ok(EvolutionPhase::TpAgb)
        } else {
            Ok(EvolutionPhase::Other)
        }
    }

    /// MESA's `center_value` of a cell quantity `p` (surface first): its
    /// `dq`-weighted mean over the innermost `center_avg_value_dq`
    /// (`star_utils.f90:1210-1229`).
    #[must_use]
    pub fn center_value(&self, p: &[f64]) -> f64 {
        let (_, dq) = self.q_dq();
        center_mean(dq, self.ctl.center_avg_value_dq, |k| p[k])
    }

    /// MESA's `center_avg_x` of species `sp` (`None`: not in the network,
    /// zero; `star_utils.f90:3632-3655`).
    #[must_use]
    pub fn center_avg_x(&self, sp: Option<usize>) -> f64 {
        let Some(j) = sp else { return 0.0 };
        let (_, dq) = self.q_dq();
        center_mean(dq, self.ctl.center_avg_value_dq, |k| {
            self.state.x.get(j, k)
        })
    }

    /// `log_center_density`: `center_value(lnd)/ln10` (`report.f90:173`).
    #[must_use]
    pub fn log_center_density(&self) -> f64 {
        self.center_value(&self.state.ln_rho) / LN10
    }

    /// `center_gamma`: `center_value(gam)` (`do_one_utils.f90:651`), with
    /// MESA's plasma coupling of a cell
    /// `gam = z53bar qe^2 (4/3 pi avo rho zbar/abar)^(1/3) / (kerg T)`
    /// (`micro.f90:480-481`) and `abar`, `zbar`, `z53bar` of
    /// `basic_composition_info` (`chem_lib.f90:164-243`, summed in species
    /// order), with MESA's `exp` and `pow` (`math_lib_crmath.f90`, as
    /// `spyres_math` holds them; not the correctly rounded pair of the
    /// `Exact` policy).
    #[must_use]
    pub fn center_gamma(&self) -> f64 {
        let cat = spyres_chem::NuclideCatalog::builtin_ref();
        let sp = self.species;
        let z53: Vec<f64> = sp
            .names()
            .iter()
            .map(|n| cat.get_by_name(n).map_or(f64::NAN, |e| e.z53))
            .collect();
        let (_, dq) = self.q_dq();
        let x = &self.state.x;
        center_mean(dq, self.ctl.center_avg_value_dq, |k| {
            let (mut sum_x, mut sum_y, mut sum_yz, mut sum_y53) =
                (0.0, 0.0, 0.0, 0.0);
            for (j, ((a, z), z53)) in
                sp.a().iter().zip(sp.z()).zip(&z53).enumerate()
            {
                let xj = x.get(j, k);
                let y = xj / a;
                sum_x += xj;
                sum_y += y;
                sum_yz += y * z;
                sum_y53 += y * z53;
            }
            let abar = sum_x / sum_y;
            let zbar = sum_yz * abar;
            let z53bar = sum_y53 * abar;
            let rho = spyres_math::exp(self.state.ln_rho[k]);
            let t = spyres_math::exp(self.state.ln_t[k]);
            z53bar
                * Q_ELECTRON
                * Q_ELECTRON
                * spyres_math::pow(
                    4.0 / 3.0 * PI * AVO * rho * zbar / abar,
                    1.0 / 3.0,
                )
                / (BOLTZM * t)
        })
    }

    /// `log_center_temperature`: `center_value(lnT)/ln10`
    /// (`report.f90:175`).
    #[must_use]
    pub fn log_center_temperature(&self) -> f64 {
        self.center_value(&self.state.ln_t) / LN10
    }

    /// `he_core_mass` (Msun) of MESA's `get_core_info`
    /// (`report.f90:1029-1190`).
    ///
    /// # Errors
    /// Where MESA stops in `set_core_info` (`report.f90:1238-1240`).
    pub fn he_core_mass(&self) -> Result<f64, StarError> {
        self.cores().map(|c| c.he)
    }

    /// `co_core_mass` (Msun) of the same search.
    ///
    /// # Errors
    /// As [`Report::he_core_mass`].
    pub fn co_core_mass(&self) -> Result<f64, StarError> {
        self.cores().map(|c| c.co)
    }

    /// `fe_core_mass` (Msun) of the same search: zero without an iron
    /// core.
    ///
    /// # Errors
    /// As [`Report::he_core_mass`].
    pub fn fe_core_mass(&self) -> Result<f64, StarError> {
        self.cores().map(|c| c.fe)
    }

    /// `neutron_rich_core_mass` (Msun), matching
    /// `star/private/report.f90:1066-1080` and
    /// `crates/spyres-star/src/state/core_boundaries.rs:176-199, 475-483`
    /// with default `neutron_rich_core_boundary_Ye_max = 0.48`. Returns `0.0`
    /// when no cell has `ye <= 0.48`.
    #[must_use]
    pub fn neutron_rich_core_mass(&self) -> f64 {
        let st = self.state;
        let nz = st.n_zones();
        let ns = st.x.n_species();
        if nz == 0 || ns == 0 {
            return 0.0;
        }
        let az: Vec<(f64, f64)> = (0..ns)
            .map(|j| (self.species.a()[j], self.species.z()[j]))
            .collect();
        let mut x_cell = vec![0.0_f64; ns];
        for k in 0..nz {
            for (j, slot) in x_cell.iter_mut().enumerate() {
                *slot = st.x.get(j, k);
            }
            if crate::glitches::ye(&x_cell, &az)
                <= NEUTRON_RICH_CORE_BOUNDARY_YE_MAX
            {
                let (q, dq) = self.q_dq();
                let core_q = if k == 0 {
                    1.0
                } else {
                    let jm1 = maxloc(ns, |j| st.x.get(j, k - 1));
                    let j00 = maxloc(ns, |j| st.x.get(j, k));
                    let qm1 = q[k - 1] - 0.5 * dq[k - 1];
                    let q00 = q[k] - 0.5 * dq[k];
                    let dm1 = st.x.get(j00, k - 1) - st.x.get(jm1, k - 1);
                    let d00 = st.x.get(j00, k) - st.x.get(jm1, k);
                    #[allow(clippy::float_cmp)]
                    if dm1 * d00 > 0.0 || (dm1 == 0.0 && d00 == 0.0) {
                        0.5 * (qm1 + q00)
                    } else if dm1 == 0.0 {
                        qm1
                    } else if d00 == 0.0 {
                        q00
                    } else {
                        find0(qm1, dm1, q00, d00)
                    }
                };
                return self.mass_at_q(core_q);
            }
        }
        0.0
    }

    /// `fe_core_infall` (cm s^-1) as `do_report` sets it
    /// (`report.f90:376-420`): zero unless the state has velocities and an
    /// iron core, and more than `fe_core_infall_mass` of the cells inside
    /// the iron core (taken from the centre outwards until a face lies
    /// above `fe_core_mass`) move inwards; then minus the smallest
    /// velocity from the boundary cell to the centre
    /// (`report_max_infall_inside_fe_core`, `:412`) or of the whole star
    /// (`:416`). `v` is the velocity of a cell's outer face, `m(k) =
    /// M_center + q(k) xmstar` the mass inside it.
    ///
    /// The cells are tested against `fe_core_infall` itself, still zero at
    /// that point (`:403`), so the sum counts every cell moving inwards
    /// whatever its speed; the stop then compares the speed with
    /// `fe_core_infall_limit` (`do_one_utils.f90:1101`).
    ///
    /// # Errors
    /// As [`Report::he_core_mass`].
    pub fn fe_core_infall(&self) -> Result<f64, StarError> {
        let Some(v) = self.state.vel.as_deref() else {
            return Ok(0.0);
        };
        let fe_core_mass = self.fe_core_mass()?;
        if fe_core_mass <= 0.0 {
            return Ok(0.0);
        }
        let (q, _) = self.q_dq();
        let dm = &self.state.dm;
        let nz = dm.len();
        let m_center = self.state.inner.m;
        let xmstar = face_masses(dm)[0];
        let fe_core_infall = 0.0;
        let mut mass_sum = 0.0;
        // `k = nz; do while (k > 1)`, 0-based.
        let mut k = nz - 1;
        while k > 0 {
            if m_center + q[k] * xmstar > M_SUN * fe_core_mass {
                break;
            }
            if -v[k] > fe_core_infall {
                mass_sum += dm[k];
            }
            k -= 1;
        }
        if mass_sum <= self.ctl.fe_core_infall_mass * M_SUN {
            return Ok(fe_core_infall);
        }
        let from = if self.ctl.report_max_infall_inside_fe_core {
            k
        } else {
            0
        };
        Ok(-minval(&v[from..nz]))
    }

    fn cores(&self) -> Result<Cores, StarError> {
        self.cores
            .get_or_init(|| self.core_search())
            .clone()
            .map_err(StarError::Model)
    }

    /// The Fe, He and CO parts of `get_core_info` (`report.f90:1093-1188`):
    /// the iron core's hit sets its mass and ends the search for every core
    /// (`exit`, `report.f90:1103` and `1118`). The neutron-rich and O-Ne
    /// searches do not change these and are left out.
    #[allow(clippy::needless_range_loop)] // upstream's indexing
    fn core_search(&self) -> Result<Cores, String> {
        let st = self.state;
        let nz = st.n_zones();
        let ns = st.x.n_species();
        let a = self.species.a();
        let ctl = &self.ctl;
        let min_x = ctl.min_boundary_fraction;
        let (h1, he4) = (Some(self.species.h1), Some(self.species.he4));
        let (c12, o16) = (self.species.c12, self.species.o16);
        let si28 = self.species.index("si28");
        let (mut he, mut co, mut fe) = (0.0, 0.0, 0.0);
        let (mut have_he, mut have_co) = (false, false);
        for k in 0..nz {
            let a_max = a[maxloc(ns, |j| st.x.get(j, k))];
            let x = |j: usize| st.x.get(j, k);
            let hit_fe = if ctl.fe_core_boundary_si28_fraction < 0.0 {
                a_max >= A_MAX_FE
            } else if let Some(si) = si28 {
                if x(si) <= ctl.fe_core_boundary_si28_fraction {
                    let mut sumx = 0.0;
                    for j in 0..ns {
                        if a[j] >= A_MAX_FE {
                            sumx += x(j);
                        }
                    }
                    sumx >= min_x
                } else {
                    false
                }
            } else {
                false
            };
            if hit_fe {
                fe = self.core_mass_at(k)?;
                break;
            }
            if !have_co {
                let hit = if ctl.co_core_boundary_he4_fraction < 0.0 {
                    a_max >= A_MAX_CO
                } else if let (Some(y), Some(c), Some(o)) = (he4, c12, o16) {
                    x(y) <= ctl.co_core_boundary_he4_fraction
                        && x(c) + x(o) >= min_x
                } else {
                    false
                };
                if hit {
                    co = self.core_mass_at(k)?;
                    have_co = true;
                }
            }
            if !have_he {
                let hit = if ctl.he_core_boundary_h1_fraction < 0.0 {
                    a_max >= A_MAX_HE
                } else if let (Some(h), Some(y)) = (h1, he4) {
                    x(h) <= ctl.he_core_boundary_h1_fraction && x(y) >= min_x
                } else {
                    false
                };
                if hit {
                    he = self.core_mass_at(k)?;
                    have_he = true;
                }
            }
        }
        Ok(Cores { he, co, fe })
    }

    /// `core_m` of `set_core_info` at cell `k` (0-based; MESA's `k + 1`):
    /// the crossing of the two dominant species between the centres of
    /// cells `k - 1` and `k`, then `get_info_at_q` (`report.f90:1212-1259`).
    fn core_mass_at(&self, k: usize) -> Result<f64, String> {
        let (q, dq) = self.q_dq();
        let st = self.state;
        let ns = st.x.n_species();
        let core_q = if k == 0 {
            1.0
        } else {
            let jm1 = maxloc(ns, |j| st.x.get(j, k - 1));
            let j00 = maxloc(ns, |j| st.x.get(j, k));
            let qm1 = q[k - 1] - 0.5 * dq[k - 1];
            let q00 = q[k] - 0.5 * dq[k];
            let dm1 = st.x.get(j00, k - 1) - st.x.get(jm1, k - 1);
            let d00 = st.x.get(j00, k) - st.x.get(jm1, k);
            #[allow(clippy::float_cmp)]
            if dm1 * d00 > 0.0 {
                return Err(format!(
                    "bad args for set_core_info at cell {}: {dm1:e} {d00:e} \
                     (report.f90:1238-1240)",
                    k + 1
                ));
            } else if dm1 == 0.0 && d00 == 0.0 {
                0.5 * (qm1 + q00)
            } else if dm1 == 0.0 {
                qm1
            } else if d00 == 0.0 {
                q00
            } else {
                find0(qm1, dm1, q00, d00)
            }
        };
        Ok(self.mass_at_q(core_q))
    }

    /// `bdy_m` of `get_info_at_q` (Msun, `report.f90:1262-1330`): zero for
    /// `q <= 0` and when the boundary lies in the innermost cell (MESA
    /// returns there before setting it, `report.f90:1291-1294`), the star's
    /// mass in the outermost cell, else `(M_center + xmstar q)/Msun`.
    fn mass_at_q(&self, bdy_q: f64) -> f64 {
        let (q, _) = self.q_dq();
        let nz = q.len();
        if bdy_q <= 0.0 {
            return 0.0;
        }
        let k = k_for_q(q, bdy_q);
        let m_center = self.state.inner.m;
        let xmstar = face_masses(&self.state.dm)[0];
        if k >= nz {
            0.0
        } else if k <= 1 {
            (m_center + xmstar) / M_SUN
        } else {
            (m_center + xmstar * bdy_q) / M_SUN
        }
    }
}

/// The `dq`-weighted mean of `f(k)` over the innermost `cdq` of the star,
/// cells taken from the centre outwards, as MESA's `center_value` and
/// `center_avg_x` form it (`star_utils.f90:1210-1229`, `3632-3655`).
fn center_mean(dq: &[f64], cdq: f64, f: impl Fn(usize) -> f64) -> f64 {
    let (mut sum_x, mut sum_dq) = (0.0, 0.0);
    for k in (0..dq.len()).rev() {
        let d = dq[k];
        let dx = f(k) * d;
        if sum_dq + d >= cdq {
            sum_x += dx * (cdq - sum_dq) / d;
            sum_dq = cdq;
            break;
        }
        sum_x += dx;
        sum_dq += d;
    }
    sum_x / sum_dq
}

/// Fortran's `minval` of a non-empty slice: the first smallest value.
fn minval(x: &[f64]) -> f64 {
    let mut best = x[0];
    for &v in &x[1..] {
        if v < best {
            best = v;
        }
    }
    best
}

/// Fortran's `maxloc` over `n` values `x(j)`: the first index of the
/// largest (0-based).
fn maxloc(n: usize, x: impl Fn(usize) -> f64) -> usize {
    let mut best = 0;
    for j in 1..n {
        if x(j) > x(best) {
            best = j;
        }
    }
    best
}

/// MESA's `k_for_q`, 1-based: `k` with `q(k) >= bdy_q > q(k) - dq(k)`
/// (`star_utils.f90:309-326`); `q` is 0-based, surface first.
#[allow(clippy::needless_range_loop)] // upstream's indexing
fn k_for_q(q: &[f64], bdy_q: f64) -> usize {
    let nz = q.len();
    if bdy_q >= 1.0 {
        return 1;
    } else if bdy_q <= q[nz - 1] {
        return nz;
    }
    for k in 1..nz {
        if bdy_q > q[k] {
            return k;
        }
    }
    nz
}

/// MESA's `get_ejecta_mass` (`g`, `star_utils.f90:1924-1966`): mass above
/// the outermost face where velocity drops below local escape speed.
#[must_use]
pub fn ejecta_mass_g(state: &State, cgrav: f64) -> f64 {
    if state.u.is_none() && state.vel.is_none() {
        return 0.0;
    }
    let nz = state.n_zones();
    if nz == 0 {
        return 0.0;
    }
    let mf = face_masses(&state.dm);
    let mut prev = 0.0_f64;
    let mut prefix = 0.0_f64;
    for k in 0..nz {
        let v = if let Some(u) = state.u.as_deref() {
            if k == 0 {
                u[0]
            } else {
                0.5 * (u[k - 1] + u[k])
            }
        } else if let Some(vel) = state.vel.as_deref() {
            vel[k]
        } else {
            0.0
        };
        let r_k = Exact::exp(state.ln_r[k]);
        let m_k = state.inner.m + mf[k];
        let vesc2 = 2.0 * cgrav * m_k / r_k;
        if !(vesc2 > 0.0 && vesc2.is_finite()) {
            return 0.0;
        }
        let ratio = v / vesc2.sqrt();
        if ratio < 1.0 {
            if k == 0 {
                return 0.0;
            }
            let dm =
                find0(0.0, prev - 1.0, state.dm[k - 1], ratio - 1.0).max(0.0);
            return prefix + dm;
        }
        if k > 0 {
            prefix += state.dm[k - 1];
        }
        prev = ratio;
    }
    prefix + state.dm[nz - 1]
}

/// `find0` (`num/public/num_lib.f90:517-534`): the zero of the line
/// through `(x1, y1)` and `(x2, y2)`, kept between them when the ends
/// bracket it.
#[must_use]
pub fn find0(x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    let a = (x1 * y2) - (x2 * y1);
    let b = y2 - y1;
    // Upstream's two midpoint branches, in its order.
    let mut x = if (a.abs() >= b.abs() * 1e99
        && ((y1 >= 0.0 && y2 <= 0.0) || (y1 <= 0.0 && y2 >= 0.0)))
        || b == 0.0
    {
        0.5 * (x1 + x2)
    } else {
        a / b
    };
    if y1 * y2 <= 0.0 {
        if x > x1.max(x2) {
            x = x1.max(x2);
        }
        if x < x1.min(x2) {
            x = x1.min(x2);
        }
    }
    x
}

/// `conv_mx1_top` and `conv_mx1_bot` (fractions of `xmstar`) of the mixing
/// table `t`: the top and bottom of its convective region of largest `dq`,
/// each `q - cz_bdy_dq` at its end face, both zero when no region convects
/// (`find_conv_mx_regions`, `report.f90:595-640`, over the regions of
/// `get_mixing_regions`, `report.f90:1389-1417`).
#[must_use]
pub fn conv_mx1(t: &MixTable) -> (f64, f64) {
    let mut best: Option<(usize, usize)> = None;
    let mut best_dq = 0.0;
    for (class, top, bot) in mixing_regions(&t.class) {
        if class != MixClass::Convective {
            continue;
        }
        let mut mx_dq = 0.0;
        for d in &t.dq[top..=bot] {
            mx_dq += d;
        }
        if mx_dq > best_dq {
            best_dq = mx_dq;
            best = Some((top, bot));
        }
    }
    best.map_or((0.0, 0.0), |(top, bot)| {
        (t.q[top] - t.cz_bdy_dq[top], t.q[bot] - t.cz_bdy_dq[bot])
    })
}

/// MESA's `max_num_mixing_regions` (`star_data/public/star_data_def.inc`).
const MAX_NUM_MIXING_REGIONS: usize = 100;

/// `get_mixing_regions` (`report.f90:1389-1417`): runs of one mixing type
/// other than none, as `(type, top, bottom)` (0-based faces, surface
/// first), at most `max_num_mixing_regions`.
#[must_use]
#[allow(clippy::needless_range_loop)] // upstream's indexing
pub fn mixing_regions(class: &[MixClass]) -> Vec<(MixClass, usize, usize)> {
    let nz = class.len();
    let mut out = Vec::new();
    if nz == 0 {
        return out;
    }
    let mut cur = class[0];
    let mut cur_top = 0;
    for k in 1..nz {
        let prev = cur;
        cur = class[k];
        if cur == prev && k + 1 < nz {
            continue;
        }
        if prev != MixClass::None {
            let bot = if k + 1 == nz { k } else { k - 1 };
            out.push((prev, cur_top, bot));
            if out.len() == MAX_NUM_MIXING_REGIONS {
                break;
            }
        }
        cur_top = k;
    }
    out
}

#[cfg(test)]
mod tests {
    use spyres_next_engine::state::SpeciesMajor;

    use super::{EvolutionPhase, Report, ReportControls};
    use crate::consts::{G, LN10, L_SUN, M_SUN};
    use crate::species::Species;
    use spyres_next_engine::state::State;

    #[test]
    fn phase_of_evolution_respects_cgrav_surf() {
        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let ns = sp.n();
        let i_h1 = sp.index("h1").expect("h1");
        let i_he4 = sp.index("he4").expect("he4");
        let i_c12 = sp.index("c12").expect("c12");
        let i_o16 = sp.index("o16").expect("o16");
        let nz = 4_usize;
        let dm = vec![0.05 * M_SUN, 0.30 * M_SUN, 0.30 * M_SUN, 0.35 * M_SUN];
        let mut x = SpeciesMajor::zeros(ns, nz);
        for k in 0..nz {
            x.set(i_h1, k, 0.0);
            x.set(i_he4, k, if k == 0 { 0.5 } else { 1.0e-6 });
            x.set(i_c12, k, if k == 0 { 0.2 } else { 0.4 });
            x.set(i_o16, k, if k == 0 { 0.3 } else { 0.6 });
        }
        // Choose r0 so G * M_SUN / r0^2 = 7.0e5 (below 1e6 WD guard),
        // while 2 * G * M_SUN / r0^2 = 1.4e6 (above 1e6 WD guard).
        let r0 = (G * M_SUN / 7.0e5).sqrt();
        let s = State {
            dm,
            ln_rho: vec![10.0; nz],
            ln_t: vec![8.0 * LN10; nz],
            ln_r: vec![r0.ln(); nz],
            lum: vec![1.0e3 * L_SUN; nz],
            x,
            ..State::default()
        };
        let eps_cats =
            vec![0.0; nz * spyres_next_engine::micro::NUM_EPS_CATEGORIES];
        let p_default =
            Report::new(&s, &sp, &eps_cats, ReportControls::default())
                .phase_of_evolution(true)
                .expect("phase");
        let p_g = Report::new(&s, &sp, &eps_cats, ReportControls::default())
            .with_cgrav_surf(G)
            .phase_of_evolution(true)
            .expect("phase");
        let p_2g = Report::new(&s, &sp, &eps_cats, ReportControls::default())
            .with_cgrav_surf(2.0 * G)
            .phase_of_evolution(true)
            .expect("phase");
        assert_eq!(p_default, EvolutionPhase::TpAgb);
        assert_eq!(p_g, p_default);
        assert_eq!(p_2g, EvolutionPhase::Other);
    }
}
