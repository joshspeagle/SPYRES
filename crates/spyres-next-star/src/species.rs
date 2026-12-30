// SPDX-License-Identifier: GPL-3.0-or-later
//! The species of the star, from its network (`#2228`).
//!
//! The network fixes the species, their order in the state and their
//! number. [`Species`] holds what the star needs of them: names, mass
//! numbers `A` as integers (so that every reaction conserves
//! `sum_i A_i Y_i` exactly and mass fractions `X_i = A_i Y_i` sum to one,
//! with `Y_i` in mol g^-1 and the atomic mass unit as the mass of one
//! nucleon), charge numbers `Z`, and the indices of the species the star
//! reads by name. [`StarNetwork`] pairs the table with the compiled network
//! it came from, so the two cannot disagree.

use std::ops::Deref;
use std::sync::Arc;

use spyres_next_engine::state::SpeciesMajor;
use spyres_next_engine::Nuclide;
use spyres_next_net::a21::A21Balance;
use spyres_next_net::provider::{CompiledNetwork, EpsOnly};

/// Species of a network, in state order.
#[derive(Debug, Clone, PartialEq)]
pub struct Species {
    names: Vec<String>,
    a: Vec<f64>,
    z: Vec<f64>,
    /// Index of hydrogen-1, which every star network must hold: the burn
    /// error measure, MESA's centre limits and the history read it.
    pub h1: usize,
    /// Index of helium-4, which every star network must hold: the burn
    /// error measure, the mesh function and the history read it.
    pub he4: usize,
    /// Index of carbon-12, when the network has it.
    pub c12: Option<usize>,
    /// Index of oxygen-16, when the network has it.
    pub o16: Option<usize>,
}

impl Species {
    /// The table of species with names `names`, mass numbers `a` and charge
    /// numbers `z` (all in state order).
    ///
    /// # Errors
    /// When the lengths differ, a name repeats, a mass number is not a
    /// positive integer, or `h1` or `he4` is missing.
    pub fn new(
        names: Vec<String>,
        a: Vec<f64>,
        z: Vec<f64>,
    ) -> Result<Self, String> {
        if a.len() != names.len() || z.len() != names.len() {
            return Err(format!(
                "{} species names, {} mass numbers, {} charge numbers",
                names.len(),
                a.len(),
                z.len()
            ));
        }
        for (i, n) in names.iter().enumerate() {
            if names[..i].contains(n) {
                return Err(format!("species {n} listed twice"));
            }
            #[allow(clippy::float_cmp)]
            if !(a[i] >= 1.0 && a[i].fract() == 0.0) {
                return Err(format!(
                    "species {n}: mass number {} is not a positive integer",
                    a[i]
                ));
            }
        }
        let find = |name: &str| names.iter().position(|n| n == name);
        let need = |name: &str| {
            find(name).ok_or_else(|| {
                format!(
                    "network species {names:?} lack {name}, which the star \
                     reads by name (burn error measure, mesh function, \
                     centre limits, history)"
                )
            })
        };
        let (h1, he4) = (need("h1")?, need("he4")?);
        let (c12, o16) = (find("c12"), find("o16"));
        Ok(Self {
            names,
            a,
            z,
            h1,
            he4,
            c12,
            o16,
        })
    }

    /// The species of a compiled network, with its integer mass numbers.
    ///
    /// # Errors
    /// As [`Species::new`].
    pub fn from_network(net: &CompiledNetwork) -> Result<Self, String> {
        let sp = net.species();
        Self::new(
            sp.iter().map(|s| s.name.clone()).collect(),
            sp.iter().map(|s| s.a).collect(),
            sp.iter().map(|s| s.z).collect(),
        )
    }

    /// The species of the network file `net_name` from its definition
    /// alone, without compiling it (the same names, `A = Z + N` and `Z` as
    /// [`Species::from_network`]).
    ///
    /// # Errors
    /// When the network cannot be loaded, or as [`Species::new`].
    pub fn of_net_name(net_name: &str) -> Result<Self, String> {
        Self::of_net_in_dir(net_name, None)
    }

    /// As [`Species::of_net_name`], reading the network file from the
    /// case's work directory `dir` first, as MESA does
    /// (`net/private/net_initialize.f90:286-302`;
    /// [`spyres_next_micro::species_of_net_in_dir`]). Every caller with a
    /// case passes its folder (`StarConfig::special_rates.dir`).
    ///
    /// # Errors
    /// As [`Species::of_net_name`].
    pub fn of_net_in_dir(
        net_name: &str,
        dir: Option<&std::path::Path>,
    ) -> Result<Self, String> {
        let sp = spyres_next_micro::species_of_net_in_dir(net_name, dir)?;
        Self::new(
            sp.iter().map(|s| s.name.clone()).collect(),
            sp.iter().map(|s| s.a).collect(),
            sp.iter().map(|s| s.z).collect(),
        )
    }

    /// Number of species.
    #[must_use]
    pub fn n(&self) -> usize {
        self.names.len()
    }

    /// Species names in state order, as written in history columns.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Mass numbers `A` in state order (dimensionless, integer valued).
    #[must_use]
    pub fn a(&self) -> &[f64] {
        &self.a
    }

    /// Charge numbers `Z` in state order (dimensionless).
    #[must_use]
    pub fn z(&self) -> &[f64] {
        &self.z
    }

    /// Index of the species `name`, if the network has it.
    #[must_use]
    pub fn index(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    /// The species as engine nuclides, in state order.
    #[must_use]
    pub fn nuclides(&self) -> Vec<Nuclide> {
        self.a
            .iter()
            .zip(&self.z)
            .map(|(&a, &z)| Nuclide { a, z })
            .collect()
    }

    /// Mean mass and charge numbers `(abar, zbar)` of zone `k` of `x`
    /// (mass fractions in this table's order).
    #[must_use]
    pub fn abar_zbar(&self, x: &SpeciesMajor, k: usize) -> (f64, f64) {
        let (mut inv_a, mut z_over_a) = (0.0, 0.0);
        for s in 0..self.n() {
            let xs = x.get(s, k);
            inv_a += xs / self.a[s];
            z_over_a += xs * self.z[s] / self.a[s];
        }
        (1.0 / inv_a, z_over_a / inv_a)
    }

    /// The plasma coupling parameter of cell `k` at density `rho` (g cm^-3)
    /// and temperature `t` (K), MESA's `gam` (`star/private/micro.f90:480-481`):
    /// `z53bar qe^2 (4 pi / 3 avo rho zbar / abar)^(1/3) / (k T)`, with
    /// `z53bar = abar sum_i (X_i / A_i) Z_i^(5/3)`
    /// (`chem/public/chem_lib.f90:229-233`). Dimensionless.
    #[must_use]
    pub fn plasma_gamma(
        &self,
        x: &SpeciesMajor,
        k: usize,
        rho: f64,
        t: f64,
    ) -> f64 {
        use crate::consts::{AVO, BOLTZM, PI, Q_ELECTRON};
        use spyres_next_num::{Exact, MathPolicy};
        let (abar, zbar) = self.abar_zbar(x, k);
        let mut z53 = 0.0;
        for s in 0..self.n() {
            z53 += x.get(s, k) / self.a[s] * Exact::pow(self.z[s], 5.0 / 3.0);
        }
        let z53bar = z53 * abar;
        z53bar
            * Q_ELECTRON
            * Q_ELECTRON
            * Exact::pow(4.0 / 3.0 * PI * AVO * rho * zbar / abar, 1.0 / 3.0)
            / (BOLTZM * t)
    }

    /// Checks that `names` (for example a capture's species; `what` says
    /// whose) are this table's species in this order.
    ///
    /// # Errors
    /// When they are not.
    pub fn check_names(
        &self,
        names: &[String],
        what: &str,
    ) -> Result<(), String> {
        if names == self.names.as_slice() {
            Ok(())
        } else {
            Err(format!(
                "{what} has species {names:?}; the network has {:?}",
                self.names
            ))
        }
    }
}

/// A compiled network with its species table; dereferences to the
/// network.
#[derive(Debug)]
pub struct StarNetwork {
    net: Arc<CompiledNetwork>,
    /// The same network filling only the energy outputs, for the
    /// structure (#2228).
    eps: Arc<EpsOnly>,
    /// The network's species.
    pub species: Arc<Species>,
    /// The equation of state whose degeneracy the weak rates read
    /// (#2205), attached once by the recipe.
    eos: std::sync::OnceLock<spyres_next_micro::OracleEos>,
}

impl StarNetwork {
    /// Pairs `net` with its species table.
    ///
    /// # Errors
    /// As [`Species::from_network`].
    pub fn new(net: CompiledNetwork) -> Result<Self, String> {
        let species = Arc::new(Species::from_network(&net)?);
        let net = Arc::new(net);
        Ok(Self {
            eps: Arc::new(EpsOnly(Arc::clone(&net))),
            net,
            species,
            eos: std::sync::OnceLock::new(),
        })
    }

    /// Attaches the equation of state whose degeneracy `eta` the network
    /// reads (#2205). A second call keeps the first EOS.
    pub fn attach_eos(&self, eos: &spyres_next_micro::OracleEos) {
        let _ = self.eos.set(eos.clone());
    }

    /// The degeneracy `[eta, d/d ln rho, d/d ln T]` of every zone of
    /// `state` from the attached EOS (its side table where current), for
    /// direct zone evaluations; zeros when the network does not read
    /// `eta`.
    ///
    /// # Errors
    /// No EOS attached while the network reads `eta`, or an EOS failure.
    pub fn eta_of(
        &self,
        state: &spyres_next_engine::state::State,
    ) -> Result<Vec<[f64; 3]>, String> {
        if !self.net.reads_eta() {
            return Ok(vec![[0.0; 3]; state.n_zones()]);
        }
        let eos = self.eos.get().ok_or_else(|| {
            "the network reads the EOS degeneracy eta and no EOS is attached"
                .to_string()
        })?;
        let mut b = crate::physics::thermo_batch(&self.species, state);
        eos.fill_eta(&mut b)
            .map_err(|e| format!("EOS degeneracy: {e}"))?;
        Ok(b.eta)
    }

    /// The shared compiled network (for the chunked evaluations, which
    /// take the network by `Arc`).
    #[must_use]
    pub fn network(&self) -> &Arc<CompiledNetwork> {
        &self.net
    }

    /// The network filling only `eps_nuc` (with its partials), the
    /// reaction neutrino loss and the categories: what the structure reads
    /// (#2228).
    #[must_use]
    pub fn eps_network(&self) -> &Arc<EpsOnly> {
        &self.eps
    }

    /// Loads and compiles the network file `net_name` with MESA's default
    /// strong-rate cut of a star (none,
    /// [`crate::recipe::MESA_NET_LOG_TCUT`]).
    ///
    /// # Errors
    /// When the network cannot be compiled, or as [`StarNetwork::new`].
    pub fn from_name(net_name: &str) -> Result<Self, String> {
        Self::from_name_with(
            net_name,
            A21Balance::default(),
            crate::recipe::MESA_NET_LOG_TCUT,
        )
    }

    /// As [`StarNetwork::from_name`], with the He4 balance of an `approx21`
    /// network (`#526`; other networks ignore it) and the strong-rate cut
    /// `[lo, lim]` in `log10 T` ([`CompiledNetwork::set_log_tcut`]), as a
    /// star sets it from its controls (`star/private/net.f90:741`).
    ///
    /// # Errors
    /// As [`StarNetwork::from_name`].
    pub fn from_name_with(
        net_name: &str,
        balance: A21Balance,
        [lo, lim]: [f64; 2],
    ) -> Result<Self, String> {
        let mut net = CompiledNetwork::from_name_with(net_name, balance)
            .map_err(|e| e.0)?;
        net.set_log_tcut(lo, lim);
        Self::new(net)
    }
}

impl StarNetwork {
    /// The network of a run: as [`StarNetwork::from_name_with`], with the
    /// case's special rate tables (borrowed from the frozen network
    /// construction, labelled) and factors
    /// ([`crate::recipe::SpecialRates`], `#2225`).
    ///
    /// # Errors
    /// Builds a network for `cfg` (`for_config_with_screening(cfg, false)`).
    ///
    /// # Errors
    /// As [`StarNetwork::from_name_with`], when a table file cannot be
    /// read, or when a reaction with a factor is not in the network.
    pub fn for_config(cfg: &crate::recipe::StarConfig) -> Result<Self, String> {
        Self::for_config_with_screening(cfg, false)
    }

    /// As [`Self::for_config`], optionally disabling plasma screening
    /// (`other_screening` returning `screen = 1`).
    ///
    /// # Errors
    /// As [`Self::for_config`].
    pub fn for_config_with_screening(
        cfg: &crate::recipe::StarConfig,
        no_screening: bool,
    ) -> Result<Self, String> {
        let sr = &cfg.special_rates;
        // The network file is looked for in the case's work directory
        // first, as MESA does (`net/private/net_initialize.f90:286-302`).
        let mut net = if sr.rate_tables_dir.is_some()
            || !sr.is_empty()
            || cfg.special_weak_rates.is_some()
        {
            CompiledNetwork::from_name_in_dir_with_local_rates(
                &cfg.net_name,
                &sr.tables,
                sr.dir.as_deref(),
                sr.rate_tables_dir.as_deref(),
                cfg.a21_balance,
                cfg.special_weak_rates.as_ref(),
            )
            .map_err(|e| e.0)?
        } else {
            CompiledNetwork::from_name_in_dir_with_special_weak(
                &cfg.net_name,
                &sr.tables,
                sr.dir.as_deref(),
                cfg.a21_balance,
                cfg.special_weak_rates.as_ref(),
            )
            .map_err(|e| e.0)?
        };
        if !sr.factors.is_empty() {
            net.set_special_rate_factors(&sr.factors).map_err(|e| e.0)?;
        }
        let [lo, lim] = cfg.net_log_tcut;
        net.set_log_tcut(lo, lim);
        net.set_max_safe_logt(cfg.max_safe_logt_for_rates);
        let (ff, min_t) = cfg.fe56ec;
        net.set_fe56ec(ff, min_t);
        net.set_output_factors(cfg.eps_nuc_factor, cfg.dxdt_nuc_factor);
        net.set_max_abar_for_burning(cfg.max_abar_for_burning);
        net.set_screening_mode(cfg.screening_mode)
            .map_err(|e| e.0)?;
        net.set_use_3a_fl87(cfg.use_3a_fl87).map_err(|e| e.0)?;
        if no_screening {
            net.set_no_screening(true);
        }
        if let Some(rc) = &cfg.receipts {
            rc.take(
                "use_3a_fl87",
                crate::receipts::ReceiptValue::Bool(cfg.use_3a_fl87),
                "StarNetwork::for_config",
                "crates/spyres-next-star/src/species.rs:394",
            );
        }
        Self::new(net)
    }
}

impl Deref for StarNetwork {
    type Target = CompiledNetwork;

    fn deref(&self) -> &CompiledNetwork {
        &self.net
    }
}

#[cfg(test)]
mod tests {
    use super::Species;
    use spyres_next_engine::state::SpeciesMajor;

    fn basic() -> Species {
        let names = ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"];
        Species::new(
            names.iter().map(|s| (*s).to_owned()).collect(),
            vec![1.0, 3.0, 4.0, 12.0, 14.0, 16.0, 20.0, 24.0],
            vec![1.0, 2.0, 2.0, 6.0, 7.0, 8.0, 10.0, 12.0],
        )
        .expect("basic species")
    }

    #[test]
    fn abar_and_zbar_of_pure_hydrogen_and_helium_are_exact() {
        let sp = basic();
        let mut x = SpeciesMajor::zeros(sp.n(), 2);
        x.set(sp.h1, 0, 1.0);
        x.set(sp.he4, 1, 1.0);
        assert_eq!(sp.abar_zbar(&x, 0), (1.0, 1.0));
        assert_eq!(sp.abar_zbar(&x, 1), (4.0, 2.0));
    }

    /// MESA's `gam` (`micro.f90:480-481`, `z53bar` from
    /// `chem_lib.f90:229-233`) against 60-digit values (mpmath 1.3.0,
    /// rounded to 17 digits) of
    /// the same formula with the same `f64` constants, for a solar-like
    /// mix of the basic net. The bound, 16 eps, covers the rounding of
    /// `4/3`, the sums and the two `pow` calls.
    #[test]
    fn plasma_gamma_matches_a_60_digit_evaluation_of_mesa_s_gam() {
        let sp = basic();
        let mix = [0.7, 0.0, 0.28, 0.004, 0.001, 0.01, 0.004, 0.001];
        let mut x = SpeciesMajor::zeros(sp.n(), 1);
        for (s, v) in mix.iter().enumerate() {
            x.set(s, 0, *v);
        }
        for (rho, t, want) in [
            (1e2, 1e6, 1.248_221_754_923_616_3),
            (1e7, 3e6, 19.312_440_531_753_347),
        ] {
            let got = sp.plasma_gamma(&x, 0, rho, t);
            assert!(
                ((got - want) / want).abs() <= 16.0 * f64::EPSILON,
                "rho {rho} T {t}: {got} against {want}"
            );
        }
    }

    #[test]
    fn table_without_he4_is_refused_with_its_name() {
        let e = Species::new(
            vec!["h1".into(), "c12".into()],
            vec![1.0, 12.0],
            vec![1.0, 6.0],
        )
        .expect_err("no he4");
        assert!(e.contains("he4"), "{e}");
    }

    #[test]
    fn table_with_non_integer_mass_number_is_refused() {
        let e = Species::new(
            vec!["h1".into(), "he4".into()],
            vec![1.007_825, 4.0],
            vec![1.0, 2.0],
        )
        .expect_err("non-integer A");
        assert!(e.contains("mass number"), "{e}");
    }

    #[test]
    fn capture_names_in_another_order_are_refused() {
        let sp = basic();
        let mut names = sp.names().to_vec();
        names.swap(0, 1);
        assert!(sp.check_names(&names, "capture").is_err());
        assert!(sp.check_names(sp.names(), "capture").is_ok());
    }

    #[test]
    fn the_core_collapse_cases_special_rates_build_on_their_network() {
        // The rate lines of MESA's core-collapse cases, on the network
        // they evolve with.
        let mut cfg = crate::recipe::StarConfig::new(
            "approx21_cr60_plus_co56.net",
            0.02,
            2.0,
        );
        let net0 = super::StarNetwork::for_config(&cfg).expect("default");
        cfg.special_rates.tables = vec![
            (
                "r_c12_ag_o16".to_owned(),
                "c12ag_deboer_sigma_0p0_2000_Tgrid.dat".to_owned(),
            ),
            (
                "r_he4_he4_he4_to_c12".to_owned(),
                "r_he4_he4_he4_to_c12_cf88.txt".to_owned(),
            ),
        ];
        cfg.special_rates.factors = vec![
            ("r_c12_ag_o16".to_owned(), 1.0),
            ("r_he4_he4_he4_to_c12".to_owned(), 1.0),
        ];
        let net = super::StarNetwork::for_config(&cfg).expect("tables");
        assert_eq!(net.species.n(), net0.species.n());
        // A factor on a reaction outside the network stops the build.
        cfg.special_rates.factors =
            vec![("r_mg24_ag_si28_not_here".to_owned(), 2.0)];
        assert!(super::StarNetwork::for_config(&cfg).is_err());
    }

    #[test]
    fn a_network_file_in_the_case_folder_is_the_runs_network() {
        // MESA reads `<work dir>/<net file>` before the bundled networks
        // (`net/private/net_initialize.f90:286-302`); a local file of a
        // bundled name wins.
        let dir = std::env::temp_dir()
            .join(format!("spyres-next-star-local-net-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("basic.net"),
            "add_isos(\n   h1\n   he4\n   c12\n   o16\n)\n",
        )
        .unwrap();
        let mut cfg = crate::recipe::StarConfig::new("basic.net", 0.02, 2.0);
        let bundled = super::StarNetwork::for_config(&cfg).expect("bundled");
        cfg.special_rates.dir = Some(dir.clone());
        let local = super::StarNetwork::for_config(&cfg);
        std::fs::remove_file(dir.join("basic.net")).unwrap();
        std::fs::remove_dir(&dir).unwrap();
        let local = local.expect("local");
        assert_eq!(bundled.species.n(), 8);
        assert_eq!(local.species.n(), 4);
        assert!(!local.uses_image());
    }
}
