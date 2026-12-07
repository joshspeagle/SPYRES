// SPDX-License-Identifier: GPL-3.0-only
//! GYRE `orbit_par_t` (`par/orbit_par_m.fypp:30-37`), the component defaults
//! only; the namelist reader `read_orbit_par` is not ported.

/// `orbit_par_t`.
#[derive(Debug, Clone, PartialEq)]
pub struct OrbitPar {
    /// Component `Omega_orb`.
    pub omega_orb: f64,
    /// Component `q`.
    pub q: f64,
    /// Component `e`.
    pub e: f64,
    /// Component `Omega_orb_units`.
    pub omega_orb_units: String,
    /// Component `tag_list`.
    pub tag_list: String,
}

impl Default for OrbitPar {
    fn default() -> Self {
        Self {
            omega_orb: 1.0,
            q: 1.0,
            e: 0.0,
            omega_orb_units: "NONE".into(),
            tag_list: String::new(),
        }
    }
}
