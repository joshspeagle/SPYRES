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
pub mod op_mono;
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
pub use op_mono::{
    blend_op_mono, frac_op_mono, op_mono_beta_for_cell, Ad2, OpMonoConfig,
    OpMonoKap, OpMonoMethod, OpMonoRuntime,
};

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
    species_of_net_in_dir(net_name, None)
}

/// As [`species_of_net`], reading the network file from the case's work
/// directory `dir` first, as MESA does (`<dir>/<file>`, then
/// `<dir>/nets/<file>`, then the bundled networks;
/// `net/private/net_initialize.f90:286-302`), with the image used only
/// when nothing in `dir` overrides the bundled files
/// ([`spyres_next_net::store::work_dir_override`]). Without `dir`, as
/// [`species_of_net`] (files relative to the process's working
/// directory).
///
/// # Errors
/// As [`species_of_net`].
pub fn species_of_net_in_dir(
    net_name: &str,
    dir: Option<&std::path::Path>,
) -> Result<Vec<Species>, String> {
    // The network's derived image when there is one (#2228), else the
    // frozen definition (which builds the whole rates catalogue).
    let im = match dir {
        None => spyres_next_net::store::image(net_name),
        Some(d) => {
            let opts = spyres_next_net::store::StoreOptions {
                work_dir: d.to_path_buf(),
                ..spyres_next_net::store::StoreOptions::from_env()
            };
            spyres_next_net::store::image_with(net_name, &opts)
        }
    };
    let frozen;
    let g: &spyres_net::NetGeneralInfo = if let Some(im) = &im {
        &im.g
    } else {
        frozen = match dir {
            None => spyres_net::NetGeneralInfo::from_name(net_name),
            Some(_) => {
                spyres_net::NetGeneralInfo::from_name_or_dir(net_name, dir)
            }
        }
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
