// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's model-atmosphere tables for `atm_option = 'table'` (`#2225`):
//! the tables' names and grids, the interpolation interface the star's
//! table boundary calls, and its provider over the frozen `spyres-atm`
//! interpolation (`atm/private/table_atm.f90`, `get_table_values`:
//! bicubic in `log g` and `Teff`, monotone cubic across metallicity).
//!
//! The blend with the `T_tau` atmosphere near and beyond a table's edges
//! and the chain to the surface partials are the star's
//! (`spyres-next-star`, `surface_table`).

use std::fmt::Debug;

/// MESA's model-atmosphere tables (`atm_table`, `get_table_id` in
/// `star/private/atm_support.f90`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtmTableName {
    /// `'photosphere'`, at `tau = 2/3`.
    Photosphere,
    /// `'tau_100'`.
    Tau100,
    /// `'tau_10'`.
    Tau10,
    /// `'tau_1'`.
    Tau1,
    /// `'tau_1m1'`, at `tau = 0.1`.
    Tau1m1,
    /// `'WD_tau_25'`.
    WdTau25,
    /// `'DB_WD_tau_25'`.
    DbWdTau25,
}

impl AtmTableName {
    /// Every table.
    pub const ALL: [Self; 7] = [
        Self::Photosphere,
        Self::Tau100,
        Self::Tau10,
        Self::Tau1,
        Self::Tau1m1,
        Self::WdTau25,
        Self::DbWdTau25,
    ];

    /// The table named `name` in an inlist, or `None`.
    #[must_use]
    pub fn from_mesa(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.mesa_name() == name.trim())
    }

    /// The name MESA reads.
    #[must_use]
    pub const fn mesa_name(self) -> &'static str {
        match self {
            Self::Photosphere => "photosphere",
            Self::Tau100 => "tau_100",
            Self::Tau10 => "tau_10",
            Self::Tau1 => "tau_1",
            Self::Tau1m1 => "tau_1m1",
            Self::WdTau25 => "WD_tau_25",
            Self::DbWdTau25 => "DB_WD_tau_25",
        }
    }

    /// The optical depth of the table's base (`get_table_base` in
    /// `atm/private/atm_table.f90`).
    #[must_use]
    pub const fn tau_base(self) -> f64 {
        match self {
            Self::Photosphere => 2.0 / 3.0,
            Self::Tau100 => 100.0,
            Self::Tau10 => 10.0,
            Self::Tau1 => 1.0,
            Self::Tau1m1 => 0.1,
            Self::WdTau25 => 25.1188,
            Self::DbWdTau25 => 25.0,
        }
    }
}

/// The grid of a table that sets the blend weights (`Atm_Info` in
/// `atm/public/atm_def.f90`).
#[derive(Debug, Clone, PartialEq)]
pub struct TableGrid {
    /// `log10 g` nodes, increasing.
    pub logg: Vec<f64>,
    /// The lowest `Teff` node (K).
    pub teff_min: f64,
    /// The highest valid `Teff` at each `log g` node (K).
    pub teff_bound: Vec<f64>,
}

/// One table evaluation (`get_table_values` in
/// `atm/private/table_atm.f90`): gas pressure (dyn cm^-2) and temperature
/// (K) with their derivatives in `Teff` (K) and `log10 g`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TableValues {
    /// `Pgas`.
    pub pgas: f64,
    /// `dPgas/dTeff`.
    pub dpgas_dteff: f64,
    /// `dPgas/dlog g`.
    pub dpgas_dlogg: f64,
    /// `T`.
    pub t: f64,
    /// `dT/dTeff`.
    pub dt_dteff: f64,
    /// `dT/dlog g`.
    pub dt_dlogg: f64,
}

/// What failed in a table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableFailure {
    /// The provider holds no such table.
    NotLoaded,
    /// The interpolation failed (for example a point on an interior knot,
    /// where upstream's search is undefined).
    Interpolation,
    /// The surface state lies off the table, or in its margin, and no
    /// off-table atmosphere is chosen (`atm_off_table_option = ''`).
    OffTable,
    /// The surface state lies wholly off the table (`beta = 0`) and the
    /// table's `tau_base` differs from the off-table relation's: MESA then
    /// moves `s% tau_base` to the relation's
    /// (`star/private/atm_support.f90:530-551`), which other parts of the
    /// star read (`tau(1)`, `star/private/star_utils.f90:882`). The engine
    /// does not follow that change, so it refuses the state.
    TauBaseChange,
}

/// A table failure, naming the table: recoverable, as MESA's `ierr` from
/// `get_surf_PT` fails the solver iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AtmTableError {
    /// The table.
    pub table: AtmTableName,
    /// What failed.
    pub failure: TableFailure,
}

macro_rules! described {
    ($self:ident, $($t:ident => $n:literal),* $(,)?) => {
        match ($self.table, $self.failure) {
            $(
                (AtmTableName::$t, TableFailure::NotLoaded) => {
                    concat!("atmosphere table '", $n, "' (not loaded)")
                }
                (AtmTableName::$t, TableFailure::Interpolation) => {
                    concat!("atmosphere table '", $n, "' (interpolation failed)")
                }
                (AtmTableName::$t, TableFailure::OffTable) => concat!(
                    "atmosphere table '",
                    $n,
                    "' (surface state off the table with no atm_off_table_option)"
                ),
                (AtmTableName::$t, TableFailure::TauBaseChange) => concat!(
                    "atmosphere table '",
                    $n,
                    "' (surface state wholly off the table, where MESA moves \
                     tau_base to the T_tau relation's; not implemented)"
                ),
            )*
        }
    };
}

impl AtmTableError {
    /// One line naming the table and the failure, for a solve failure's
    /// provider name.
    #[must_use]
    pub const fn describe(self) -> &'static str {
        described!(self,
            Photosphere => "photosphere",
            Tau100 => "tau_100",
            Tau10 => "tau_10",
            Tau1 => "tau_1",
            Tau1m1 => "tau_1m1",
            WdTau25 => "WD_tau_25",
            DbWdTau25 => "DB_WD_tau_25",
        )
    }
}

impl std::fmt::Display for AtmTableError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.describe())
    }
}

impl std::error::Error for AtmTableError {}

/// What interpolates in MESA's model-atmosphere tables.
pub trait AtmTableSource: Send + Sync + Debug {
    /// The grid of `table`.
    ///
    /// # Errors
    /// [`TableFailure::NotLoaded`] when the provider holds no such table.
    fn grid(&self, table: AtmTableName) -> Result<&TableGrid, AtmTableError>;

    /// `table` at metallicity `z` (mass fraction), `log10 g` and `Teff`
    /// (K).
    ///
    /// # Errors
    /// [`TableFailure::NotLoaded`], or [`TableFailure::Interpolation`]
    /// when the interpolation fails.
    fn values(
        &self,
        table: AtmTableName,
        z: f64,
        logg: f64,
        teff: f64,
    ) -> Result<TableValues, AtmTableError>;
}

/// The tables as the frozen `spyres-atm` holds and interpolates them
/// (MESA `26.4.1`'s `atm_data`, built in).
#[derive(Debug, Clone)]
pub struct FrozenAtmTables(Vec<(AtmTableName, i32, TableGrid)>);

impl FrozenAtmTables {
    /// The provider of `tables`.
    ///
    /// # Errors
    /// [`TableFailure::NotLoaded`] for a table the frozen crate does not
    /// hold.
    pub fn load(tables: &[AtmTableName]) -> Result<Self, AtmTableError> {
        tables
            .iter()
            .map(|&t| {
                let not_loaded = AtmTableError {
                    table: t,
                    failure: TableFailure::NotLoaded,
                };
                let id = spyres_atm::get_table_id(t.mesa_name())
                    .map_err(|_| not_loaded)?;
                let ai = spyres_atm::AtmTables::builtin()
                    .get_info(id)
                    .map_err(|_| not_loaded)?;
                let teff_min = *ai.teff_array.first().ok_or(not_loaded)?;
                if ai.logg_array.is_empty()
                    || ai.teff_bound.len() != ai.logg_array.len()
                {
                    return Err(not_loaded);
                }
                let grid = TableGrid {
                    logg: ai.logg_array.clone(),
                    teff_min,
                    teff_bound: ai.teff_bound.clone(),
                };
                Ok((t, id, grid))
            })
            .collect::<Result<_, _>>()
            .map(Self)
    }

    fn entry(
        &self,
        table: AtmTableName,
    ) -> Result<&(AtmTableName, i32, TableGrid), AtmTableError> {
        self.0.iter().find(|e| e.0 == table).ok_or(AtmTableError {
            table,
            failure: TableFailure::NotLoaded,
        })
    }
}

impl AtmTableSource for FrozenAtmTables {
    fn grid(&self, table: AtmTableName) -> Result<&TableGrid, AtmTableError> {
        Ok(&self.entry(table)?.2)
    }

    fn values(
        &self,
        table: AtmTableName,
        z: f64,
        logg: f64,
        teff: f64,
    ) -> Result<TableValues, AtmTableError> {
        let (pgas, dpgas_dteff, dpgas_dlogg, t, dt_dteff, dt_dlogg) =
            spyres_atm::get_table_values(self.entry(table)?.1, z, logg, teff)
                .map_err(|_| AtmTableError {
                table,
                failure: TableFailure::Interpolation,
            })?;
        Ok(TableValues {
            pgas,
            dpgas_dteff,
            dpgas_dlogg,
            t,
            dt_dteff,
            dt_dlogg,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AtmTableError, AtmTableName, AtmTableSource, FrozenAtmTables,
        TableFailure,
    };

    #[test]
    fn every_table_loads_with_its_mesa_name_and_a_consistent_grid() {
        let p = FrozenAtmTables::load(&AtmTableName::ALL).expect("tables");
        for t in AtmTableName::ALL {
            assert_eq!(AtmTableName::from_mesa(t.mesa_name()), Some(t));
            let g = p.grid(t).expect("grid");
            assert_eq!(g.logg.len(), g.teff_bound.len());
            assert!(g.logg.windows(2).all(|w| w[0] < w[1]), "{t:?}");
            assert!(g.teff_bound.iter().all(|&b| b > g.teff_min), "{t:?}");
        }
        assert_eq!(AtmTableName::from_mesa("tau_1000"), None);
    }

    #[test]
    fn a_table_not_loaded_and_a_failure_name_the_table() {
        let p = FrozenAtmTables::load(&[AtmTableName::Photosphere])
            .expect("photosphere");
        let e = p.grid(AtmTableName::Tau100).expect_err("not loaded");
        assert_eq!(
            e,
            AtmTableError {
                table: AtmTableName::Tau100,
                failure: TableFailure::NotLoaded,
            }
        );
        assert_eq!(e.describe(), "atmosphere table 'tau_100' (not loaded)");
        let off = AtmTableError {
            table: AtmTableName::WdTau25,
            failure: TableFailure::OffTable,
        };
        assert!(off.to_string().contains("'WD_tau_25'"));
    }
}
