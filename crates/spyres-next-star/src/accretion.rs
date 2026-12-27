// SPDX-License-Identifier: GPL-3.0-or-later
//! The composition MESA gives accreted matter (`#2225`):
//! `get_xa_for_accretion` (`star/private/adjust_xyz.f90:910-947`) from the
//! `accretion_*` and `z_fraction_*` controls, read when matter is added
//! with `accrete_same_as_surface` false, and by extras that fill a model
//! with it (`change_to_xa_for_accretion`).

use spyres_chem::{NuclideCatalog, NUM_CHEM_ELEMENTS};

use crate::error::ToyError as StarError;
use crate::model_build::chem_ids;
use crate::species::Species;

/// MESA's controls for the composition of accreted matter
/// (`star/defaults/controls.defaults`, `accretion_*` and `z_fraction_*`),
/// read by `get_xa_for_accretion` (`star/private/adjust_xyz.f90:910-947`)
/// when `accrete_same_as_surface` is false.
#[derive(Debug, Clone, PartialEq)]
pub struct AccretionComposition {
    /// `accrete_given_mass_fractions`: the species and mass fractions of
    /// `accretion_species_id(j)` and `accretion_species_xa(j)` for
    /// `j <= num_accretion_species`, in that order; `None` when false.
    pub given: Option<Vec<(String, f64)>>,
    /// `accretion_h1`, `accretion_h2`, `accretion_he3`, `accretion_he4`
    /// (mass fractions; default 0).
    pub h1: f64,
    /// `accretion_h2`.
    pub h2: f64,
    /// `accretion_he3`.
    pub he3: f64,
    /// `accretion_he4`.
    pub he4: f64,
    /// `accretion_zfracs` (default -1): a solar scale by MESA's id, 0 for
    /// the custom fractions [`Self::z_fractions`], anything else for no
    /// metals.
    pub zfracs: i32,
    /// `z_fraction_li` to `z_fraction_zn`, at index `Z - 1` (default 0).
    pub z_fractions: [f64; NUM_CHEM_ELEMENTS],
    /// `accretion_dump_missing_metals_into_heaviest` (default true).
    pub dump_missing_into_heaviest: bool,
}

/// The `z_fraction_*` controls with their elements' charge numbers.
const Z_FRACTION_CONTROLS: [(&str, usize); 28] = [
    ("z_fraction_li", 3),
    ("z_fraction_be", 4),
    ("z_fraction_b", 5),
    ("z_fraction_c", 6),
    ("z_fraction_n", 7),
    ("z_fraction_o", 8),
    ("z_fraction_f", 9),
    ("z_fraction_ne", 10),
    ("z_fraction_na", 11),
    ("z_fraction_mg", 12),
    ("z_fraction_al", 13),
    ("z_fraction_si", 14),
    ("z_fraction_p", 15),
    ("z_fraction_s", 16),
    ("z_fraction_cl", 17),
    ("z_fraction_ar", 18),
    ("z_fraction_k", 19),
    ("z_fraction_ca", 20),
    ("z_fraction_sc", 21),
    ("z_fraction_ti", 22),
    ("z_fraction_v", 23),
    ("z_fraction_cr", 24),
    ("z_fraction_mn", 25),
    ("z_fraction_fe", 26),
    ("z_fraction_co", 27),
    ("z_fraction_ni", 28),
    ("z_fraction_cu", 29),
    ("z_fraction_zn", 30),
];

impl AccretionComposition {
    /// The controls that set the accreted composition when
    /// `accrete_same_as_surface` is false, as the intake names them
    /// (`accretion_species_id(j)` and `accretion_species_xa(j)` by
    /// prefix).
    #[must_use]
    pub fn reads(name: &str) -> bool {
        name.starts_with("accretion_")
            || name.starts_with("z_fraction_")
            || name == "accrete_given_mass_fractions"
            || name == "num_accretion_species"
    }

    /// The controls from their inlist values, `value(name)` giving the
    /// value as written (`None`, `(default)` or `(unset)`: MESA's
    /// default).
    ///
    /// # Errors
    /// When a value cannot be read.
    pub fn from_controls(
        value: &dyn Fn(&str) -> Option<String>,
    ) -> Result<Self, String> {
        let value =
            |n: &str| value(n).filter(|v| v != "(default)" && v != "(unset)");
        let real = |n: &str| -> Result<f64, String> {
            value(n).map_or(Ok(0.0), |v| {
                crate::init_mod::parse_fortran_f64(v.trim())
                    .map_err(|e| format!("{n} = {v}: {e}"))
            })
        };
        let int = |n: &str, d: i64| -> Result<i64, String> {
            value(n).map_or(Ok(d), |v| {
                v.trim().parse().map_err(|e| format!("{n} = {v}: {e}"))
            })
        };
        let logical = |n: &str, d: bool| -> Result<bool, String> {
            value(n).map_or(Ok(d), |v| {
                fortran_logical(&v).ok_or(format!("{n} = {v}: not a logical"))
            })
        };
        let given = if logical("accrete_given_mass_fractions", false)? {
            let n = int("num_accretion_species", 0)?;
            let mut v = Vec::new();
            for j in 1..=n {
                let id = value(&format!("accretion_species_id({j})"))
                    .unwrap_or_default()
                    .trim()
                    .trim_matches(|c| c == '\'' || c == '"')
                    .trim()
                    .to_owned();
                v.push((id, real(&format!("accretion_species_xa({j})"))?));
            }
            Some(v)
        } else {
            None
        };
        let mut z_fractions = [0.0; NUM_CHEM_ELEMENTS];
        for (n, z) in Z_FRACTION_CONTROLS {
            z_fractions[z - 1] = real(n)?;
        }
        Ok(Self {
            given,
            h1: real("accretion_h1")?,
            h2: real("accretion_h2")?,
            he3: real("accretion_he3")?,
            he4: real("accretion_he4")?,
            zfracs: i32::try_from(int("accretion_zfracs", -1)?)
                .map_err(|e| format!("accretion_zfracs: {e}"))?,
            z_fractions,
            dump_missing_into_heaviest: logical(
                "accretion_dump_missing_metals_into_heaviest",
                true,
            )?,
        })
    }

    /// The mass fractions of accreted matter for species `sp`, as
    /// `get_xa_for_accretion` gives them (`adjust_xyz.f90:910-947`, with
    /// `get_xa_for_standard_metals` at `:950-1092`).
    ///
    /// # Errors
    /// When a species is unknown, the given fractions do not add to 1
    /// within `1e-2`, or the fractions are invalid.
    pub fn xa(&self, sp: &Species) -> Result<Vec<f64>, StarError> {
        let catalog = NuclideCatalog::builtin_ref();
        if let Some(given) = &self.given {
            let mut xa = vec![0.0; sp.n()];
            for (id, x) in given {
                if id.is_empty() {
                    continue;
                }
                // `chem_get_iso_id` then `net_iso`: an unknown isotope or
                // one not in the network is skipped (`:921-924`).
                if catalog.get_by_name(id).is_none() {
                    continue;
                }
                if let Some(i) = sp.index(id) {
                    xa[i] = *x;
                }
            }
            let sum: f64 = xa.iter().sum();
            if (1.0 - sum).abs() > 1e-2 {
                return Err(StarError::Model(format!(
                    "get_xa_for_accretion: accretion species mass fractions \
                     add to {sum}, not 1"
                )));
            }
            let sum: f64 = xa.iter().sum();
            for v in &mut xa {
                *v /= sum;
            }
            return Ok(xa);
        }
        let chem_id = chem_ids(sp)?;
        crate::init_prems::standard_metals_xa_with(
            &chem_id,
            catalog,
            [self.h1, self.h2, self.he3, self.he4],
            self.zfracs,
            Some(&self.z_fractions),
            self.dump_missing_into_heaviest,
        )
    }
}

/// A Fortran logical as written in an inlist.
fn fortran_logical(v: &str) -> Option<bool> {
    let t = v.trim().trim_matches('.').to_ascii_lowercase();
    match t.as_str() {
        "true" | "t" => Some(true),
        "false" | "f" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn species() -> Species {
        Species::new(
            vec!["h1".into(), "he4".into(), "c12".into(), "fe56".into()],
            vec![1.0, 4.0, 12.0, 56.0],
            vec![1.0, 2.0, 6.0, 26.0],
        )
        .expect("species")
    }

    fn controls(pairs: &[(&str, &str)]) -> AccretionComposition {
        let owned: Vec<(String, String)> = pairs
            .iter()
            .map(|(a, b)| ((*a).to_owned(), (*b).to_owned()))
            .collect();
        AccretionComposition::from_controls(&|n| {
            owned.iter().find(|(k, _)| k == n).map(|(_, v)| v.clone())
        })
        .expect("controls read")
    }

    #[test]
    fn logicals_read_as_fortran_writes_them() {
        assert_eq!(fortran_logical(".true."), Some(true));
        assert_eq!(fortran_logical(" .FALSE. "), Some(false));
        assert_eq!(fortran_logical("T"), Some(true));
        assert_eq!(fortran_logical("yes"), None);
    }

    #[test]
    fn unset_accretion_controls_take_mesa_defaults() {
        let c = controls(&[("accretion_h1", "(default)")]);
        assert_eq!(c.given, None);
        assert_eq!(c.zfracs, -1);
        assert!(c.dump_missing_into_heaviest);
        assert_eq!([c.h1, c.h2, c.he3, c.he4], [0.0; 4]);
        assert!(c.z_fractions.iter().all(|&z| z == 0.0));
    }

    #[test]
    fn custom_fractions_of_iron_alone_give_pure_iron_as_make_env_asks() {
        // make_env's inlist_env: no H or He, accretion_zfracs = 0,
        // z_fraction_fe = 1.
        let c =
            controls(&[("accretion_zfracs", "0"), ("z_fraction_fe", "1d0")]);
        assert_eq!(c.xa(&species()).unwrap(), vec![0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn custom_fractions_that_do_not_add_to_one_are_refused() {
        let c =
            controls(&[("accretion_zfracs", "0"), ("z_fraction_fe", "0.5")]);
        let e = c.xa(&species()).unwrap_err().to_string();
        assert!(e.contains("sum(zfrac)"), "{e}");
    }

    #[test]
    fn given_fractions_skip_species_outside_the_network_and_renormalise() {
        let c = controls(&[
            ("accrete_given_mass_fractions", ".true."),
            ("num_accretion_species", "3"),
            ("accretion_species_id(1)", "'h1'"),
            ("accretion_species_xa(1)", "0.7"),
            ("accretion_species_id(2)", "'he4'"),
            ("accretion_species_xa(2)", "0.295"),
            ("accretion_species_id(3)", "'o16'"),
            ("accretion_species_xa(3)", "0.005"),
        ]);
        let xa = c.xa(&species()).unwrap();
        let sum = 0.7 + 0.295;
        assert_eq!(xa, vec![0.7 / sum, 0.295 / sum, 0.0, 0.0]);
    }
}
