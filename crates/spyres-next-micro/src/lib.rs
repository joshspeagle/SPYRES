// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle microphysics providers for the `spyres` engine (`v0.3.0` lab,
//! `#2222`).
//!
//! Each provider here is an **oracle**: it evaluates the frozen
//! `mesa-26.4.1` leaf crates in their default strict mode and reports the
//! result through the engine's provider traits
//! (`docs/design/spyres-engine-interfaces.md` §5). Oracles implement
//! `Provider<Exact>` only (decision Q3).
//!
//! | Provider | Frozen crate | Settings |
//! | :-- | :-- | :-- |
//! | [`OracleEos`] | `spyres-eos` (`eosDT` blend) | `EosConfig::default()` |
//! | [`OracleKap`] | `spyres-kap` | `KapConfig` with `Zbase` set, other options default (`gs98`, `gs98_co`, `lowT_fa05_gs98`, conduction on) |
//! | [`OracleNeu`] | `spyres-neu` | all five channels, zero below `T = 1e7 K` as MESA does |
//!
//! The opacity needs the EOS's electron degeneracy `eta` and `ln free_e`
//! with their partials. The engine refreshes the EOS before the opacity on
//! the same batch, so [`OracleEos`] leaves those values in a shared table
//! ([`EosSide`]) that [`OracleKap`] reads when the zone's `ln rho` and
//! `ln T` match bit for bit; otherwise it evaluates the EOS itself, so the
//! result never depends on call order.
//!
//! The crate also holds the species list of a frozen network
//! ([`species_of_net`]), the frozen physical constants the star needs
//! ([`consts`]), and MESA's model-atmosphere tables over the frozen
//! `spyres-atm` interpolation ([`atm_table`]).

#![forbid(unsafe_code)]
#![allow(clippy::similar_names, clippy::many_single_char_names)]

pub mod atm_table;
pub mod chunked;
pub mod consts;
mod eos;
mod kap;
mod neu;
pub mod pool;
pub use spyres_next_engine::timers;

use spyres_next_engine::Nuclide;

pub use chunked::Chunked;
pub use eos::{finish_zone, EosSide, FinishedZone, OracleEos};
pub use kap::{
    describe_tables, KapCoOption, KapConfig, KapError, KapLowTOption,
    KapOption, KapSource, OracleKap,
};
pub use neu::OracleNeu;

/// A network species: name, chemical id and integer mass and charge
/// numbers.
#[derive(Debug, Clone, PartialEq)]
pub struct Species {
    /// MESA isotope name (`"h1"`, ...).
    pub name: String,
    /// Frozen chemical id (index into the nuclide catalogue).
    pub chem_id: usize,
    /// Mass number `A` (integer valued).
    pub a: f64,
    /// Charge number `Z`.
    pub z: f64,
}

/// The species of the frozen network file `net_name` (for example
/// `"basic.net"`), in network order.
///
/// # Errors
/// When the network cannot be loaded.
pub fn species_of_net(net_name: &str) -> Result<Vec<Species>, String> {
    // The network's derived image when there is one (#2228), else the
    // frozen definition (which builds the whole rates catalogue).
    let im = spyres_next_net::store::image(net_name);
    let frozen;
    let g: &spyres_net::NetGeneralInfo = if let Some(im) = &im {
        &im.g
    } else {
        frozen = spyres_net::NetGeneralInfo::from_name(net_name)
            .map_err(|e| e.to_string())?;
        &frozen
    };
    let cat = spyres_chem::NuclideCatalog::builtin_ref();
    g.chem_id
        .iter()
        .map(|&cid| {
            let n = cat
                .get_by_id(cid)
                .ok_or_else(|| format!("chem id {cid} not in catalogue"))?;
            #[allow(clippy::cast_precision_loss)]
            Ok(Species {
                name: n.name.clone(),
                chem_id: cid,
                a: n.z_plus_n as f64,
                z: n.z as f64,
            })
        })
        .collect()
}

/// Engine nuclides of a species list.
#[must_use]
pub fn nuclides(species: &[Species]) -> Vec<Nuclide> {
    species.iter().map(|s| Nuclide { a: s.a, z: s.z }).collect()
}
