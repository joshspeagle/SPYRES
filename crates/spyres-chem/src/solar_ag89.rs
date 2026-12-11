//! Anders & Grevesse (1989) solar isotope queries, Lodders (2003) isotopic
//! percentages, and radioactive beta-decay mapping (`get_stable_mass_frac`).
//!
//! Matches the exact Fortran double-precision accumulation in `init_ag_data`
//! (`chem_def.f90`) and `chem_lib.f90`.

use crate::solar_ag89_data::{AG89_TABLE, SOLSIZ};

/// Return the Anders & Grevesse (1989) bulk solar metal mass fraction `zsol`.
///
/// Computed by summing `solx(j)` over all isotopes with $Z_j \ge 3$ in order,
/// yielding `1.8987109631891819e-2`.
#[must_use]
pub fn ag89_zsol() -> f64 {
    let mut sum = 0.0_f64;
    for &(_, solx, iz, _, _, _) in &AG89_TABLE {
        if iz >= 3 {
            sum += solx;
        }
    }
    sum
}

/// Return the Anders & Grevesse (1989) solar electron-to-baryon ratio `yesol`.
///
/// Computed by summing $(Z_j / A_j) X_j$ over all 286 stable isotopes in order,
/// yielding `8.5280190902027331e-1`.
#[must_use]
pub fn ag89_yesol() -> f64 {
    let mut sum = 0.0_f64;
    for &(_, solx, iz, ia, _, _) in &AG89_TABLE {
        sum += (f64::from(iz) / f64::from(ia)) * solx;
    }
    sum
}

/// Look up `(Z, A, X_sol)` for a solar isotope in Anders & Grevesse (1989).
///
/// Performs an exact-case lookup trimming trailing spaces only via
/// `integer_dict_lookup` (`chem/public/chem_lib.f90:361-387`), supporting the
/// aliases `"p"` -> `"h1"` and `"d"` -> `"h2"` (`chem/public/chem_def.f90:849-855`).
#[must_use]
pub fn chem_get_solar(name: &str) -> Option<(f64, f64, f64)> {
    let target = match name.trim_end_matches(' ') {
        "p" => "h1",
        "d" => "h2",
        other => other,
    };
    AG89_TABLE.iter().find_map(|&(nm, solx, iz, ia, _, _)| {
        (nm == target).then(|| (f64::from(iz), f64::from(ia), solx))
    })
}

/// Return the Anders & Grevesse (1989) solar mass fraction $X_{\odot}(i)$.
///
/// Returns `0.0` if `name` is not in the 286-isotope table
/// (`chem_Xsol` in `chem/public/chem_lib.f90:342-358`).
#[must_use]
pub fn chem_xsol(name: &str) -> f64 {
    chem_get_solar(name).map_or(0.0, |(_, _, x)| x)
}

/// Return the Lodders (2003, Table 6) isotopic atom percentage within its
/// element for `nuclei` (e.g. `"fe56"` -> `91.754`), or `0.0` if absent.
///
/// Performs an exact-case lookup trimming trailing spaces only
/// (`lodders03_element_atom_percent` in `chem/public/chem_lib.f90:79-103` and
/// `get_lodders03_isotopic_abundance` in `chem/private/lodders_mod.f90:82-104`).
#[must_use]
pub fn lodders03_element_atom_percent(nuclei: &str) -> f64 {
    let target = nuclei.trim_end_matches(' ');
    AG89_TABLE
        .iter()
        .find_map(|&(nm, _, _, _, _, pct)| (nm == target).then_some(pct))
        .unwrap_or(0.0)
}

/// Parsed record from MESA `lodders03.data` (`lodders_mod.f90:28-80`).
#[derive(Debug, Clone, PartialEq)]
pub struct Lodders03Entry {
    /// Fixed-width isotope key (`el_name(Z)//A`, up to 8 characters).
    pub isotope: String,
    /// Atomic number $Z \in [1, 112]$.
    pub z: usize,
    /// Mass number $A$.
    pub a: usize,
    /// Isotopic atom percentage within the element.
    pub percent: f64,
    /// Abundance relative to $N(\mathrm{Si}) = 10^6$.
    pub n_si: f64,
}

/// Runtime Lodders (2003, Table 6) isotopic abundance table parsed from
/// `lodders03.data` (`read_lodders03_data` in `chem/private/lodders_mod.f90:28-80`).
#[derive(Debug, Clone)]
pub struct Lodders03Table {
    entries: Vec<Lodders03Entry>,
    by_name: std::collections::HashMap<String, usize>,
}

impl Lodders03Table {
    /// Parse a `lodders03.data` text buffer matching `read_lodders03_data`
    /// (`chem/private/lodders_mod.f90:28-80`: skips 5 header lines and stops
    /// cleanly after 500 `Z el A percent N(Si)` entries without error per `:61`).
    ///
    /// # Errors
    /// Returns [`crate::ChemError::TableParse`] if the 5-line header is
    /// truncated, a row is malformed, or $Z$ is outside $1..=112$ (guarding
    /// unchecked `el_name(Z)` indexing in `chem/private/lodders_mod.f90:64`
    /// per `#169`, `#1263`).
    pub fn from_lodders03_str(content: &str) -> Result<Self, crate::ChemError> {
        const HEADER_LINES: usize = 5;
        const MAX_NUMBER_ISOTOPES: usize = 500;
        let mut lines = content.lines();
        for hdr_idx in 0..HEADER_LINES {
            if lines.next().is_none() {
                return Err(crate::ChemError::TableParse {
                    path: "lodders03.data".to_string(),
                    detail: format!(
                        "truncated header: expected {HEADER_LINES} lines, \
                         ended at {hdr_idx}"
                    ),
                });
            }
        }
        let mut entries = Vec::new();
        let mut by_name = std::collections::HashMap::new();
        for (idx, line) in lines.enumerate() {
            if entries.len() >= MAX_NUMBER_ISOTOPES {
                // Upstream `chem/private/lodders_mod.f90:61` loops `do i = 1,
                // max_number_isotopes` and stops cleanly at 500 entries.
                break;
            }
            if line.trim().is_empty() {
                continue;
            }
            // Fortran list-directed `read(iounit, *, ...)` separates fields on both
            // ASCII whitespace and `,` (needed for upstream `lodders03.data:67`
            // `768,900` -> `N_Si = 768.0`, matching `lodders_mod.f90:62`; `#1257`).
            let toks: Vec<&str> = line
                .split(|c: char| c.is_ascii_whitespace() || c == ',')
                .filter(|s| !s.is_empty())
                .collect();
            if toks.len() < 5 {
                return Err(crate::ChemError::TableParse {
                    path: "lodders03.data".to_string(),
                    detail: format!(
                        "expected 5 columns at row {}, found {}",
                        idx + 1,
                        toks.len()
                    ),
                });
            }
            let z: usize =
                toks[0].parse().map_err(|_| crate::ChemError::TableParse {
                    path: "lodders03.data".to_string(),
                    detail: format!("invalid Z at row {}", idx + 1),
                })?;
            // Guard unchecked `el_name(Z)` indexing in
            // `chem/private/lodders_mod.f90:64` (`#169`, `#1263`).
            if !(1..=crate::elements::MAX_EL_Z).contains(&z) {
                return Err(crate::ChemError::TableParse {
                    path: "lodders03.data".to_string(),
                    detail: format!(
                        "Z out of bounds ({z}) at row {} (#1263)",
                        idx + 1
                    ),
                });
            }
            let a: usize =
                toks[2].parse().map_err(|_| crate::ChemError::TableParse {
                    path: "lodders03.data".to_string(),
                    detail: format!("invalid A at row {}", idx + 1),
                })?;
            let percent =
                spyres_math::str_to_double(toks[3]).map_err(|_| {
                    crate::ChemError::TableParse {
                        path: "lodders03.data".to_string(),
                        detail: format!("invalid percent at row {}", idx + 1),
                    }
                })?;
            let n_si = spyres_math::str_to_double(toks[4]).map_err(|_| {
                crate::ChemError::TableParse {
                    path: "lodders03.data".to_string(),
                    detail: format!("invalid N_Si at row {}", idx + 1),
                }
            })?;
            let sym = crate::elements::EL_NAME[z];
            let iso: String = format!("{sym}{a}").chars().take(8).collect();
            let pos = entries.len();
            by_name.insert(iso.clone(), pos);
            entries.push(Lodders03Entry {
                isotope: iso,
                z,
                a,
                percent,
                n_si,
            });
        }
        Ok(Self { entries, by_name })
    }

    /// Return all parsed [`Lodders03Entry`] rows in file order.
    #[must_use]
    pub fn entries(&self) -> &[Lodders03Entry] {
        &self.entries
    }

    /// Look up the Lodders (2003) atom percentage for `nuclei` (`get_lodders03_isotopic_abundance`
    /// in `chem/private/lodders_mod.f90:82-104`), trimming trailing spaces only
    /// and returning `0.0` if absent.
    #[must_use]
    pub fn get_lodders03_isotopic_abundance(&self, nuclei: &str) -> f64 {
        let key = nuclei.trim_end_matches(' ');
        self.by_name
            .get(key)
            .map_or(0.0, |&pos| self.entries[pos].percent)
    }
}

impl std::str::FromStr for Lodders03Table {
    type Err = crate::ChemError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_lodders03_str(s)
    }
}

/// Map an arbitrary nuclear network abundance vector onto the 286 stable
/// solar isotopes assuming complete beta decay (`get_stable_mass_frac`).
///
/// Special-cases ${}^8\mathrm{Be} \to 2\,{}^4\mathrm{He}$ (`abun_out(2)` `h2`
/// bug preserved verbatim from `chem/public/chem_lib.f90:620-622`, `#1257`)
/// and the 12 odd-odd branching exceptions from Frank Timmes's `decay.zip`.
#[must_use]
pub fn get_stable_mass_frac(
    z_in: &[usize],
    a_in: &[usize],
    abun_in: &[f64],
) -> Vec<f64> {
    let n = z_in.len().min(a_in.len()).min(abun_in.len());
    let mut abun_out = vec![0.0_f64; SOLSIZ];
    for i in 0..n {
        let z = z_in[i];
        let a = a_in[i];
        if z == 4 && a == 8 {
            // Upstream `chem/public/chem_lib.f90:620-622` writes `be8` decay
            // into `abun_out(2)` (`h2`) instead of `abun_out(4)` (`he4`),
            // preserved verbatim for `v0.1.0` parity (`#1257`).
            abun_out[1] += 2.0 * abun_in[i];
        }
        for (j, &(_, _, iz_u16, ia_u16, jc, _)) in AG89_TABLE.iter().enumerate()
        {
            let iz = usize::from(iz_u16);
            let ia = usize::from(ia_u16);
            if a != ia {
                continue;
            }
            let special = matches!(
                (z, a, iz),
                (17, 36, 18)
                    | (21, 46 | 48, 22)
                    | (25, 54, 24)
                    | (27, 58, 26)
                    | (29, 64, 28)
                    | (31, 70, 32)
                    | (33, 74, 32)
                    | (33, 76, 34)
                    | (35, 78, 34)
                    | (35, 80 | 82, 36)
                    | (37, 84, 36)
            );
            if jc == 0
                || (z >= iz && jc == 1)
                || (z <= iz && jc == 2)
                || (z == iz && jc == 3)
                || special
            {
                abun_out[j] += abun_in[i];
            }
        }
    }
    let total: f64 = abun_out.iter().sum();
    for val in &mut abun_out {
        *val = spyres_math::f_div_mesa(*val, total);
    }
    abun_out
}
