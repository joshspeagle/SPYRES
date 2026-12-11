// SPDX-License-Identifier: GPL-3.0-or-later
//! The module state of MESA `rates` and the routines that build it from
//! MESA's own data files (`rates/public/rates_def.f90`,
//! `rates/private/rates_names.f90`, `rates/private/load_weak.f90`,
//! `rates/private/reaclib_input.f90`, `rates/private/rates_initialize.f90`).
//!
//! Upstream keeps these variables in modules and fills them during
//! `rates_init` (`rates/public/rates_lib.f90:34-96`). [`RatesState`] holds
//! the same variables, with the same 1-based contents, and its methods are
//! the upstream routines in upstream's order, reading the files upstream
//! reads (`<mesa_data_dir>/rates_data/...`, the run directory, the rates
//! cache directory) and writing the caches upstream writes.
//!
//! The engine still evaluates rates from the prebuilt catalog
//! ([`crate::RatesCatalog`]); switching it onto this state needs MESA's
//! `rates_data` directory at run time, which no SPYRES data bundle ships yet.

mod initialize;
mod load_weak;
mod names;
mod reaclib;
mod suzuki;

use std::fmt;
use std::path::{Path, PathBuf};

use spyres_chem::NuclideCatalog;
use spyres_utils::{IntegerDict, Token, Tokenizer};

use crate::rates_api::{set_rattab_range, RattabRange};
use crate::reaclib_input::{ExtractedRates, ReaclibData};
use crate::weaklib_setup::WeaklibRateTable;

pub use initialize::RateTableInfo;
pub use names::REACTION_NAME_ASSIGNMENTS;
pub use suzuki::SuzukiRateTable;

/// `iso_name_length` (`chem/public/chem_def.f90:63`).
pub const ISO_NAME_LENGTH: usize = 8;
/// `maxlen_reaction_Name` (`rates/public/rates_def.f90:121`).
pub const MAXLEN_REACTION_NAME: usize = 32;
/// `num_predefined_reactions` (`rates/public/rates_def.f90:627`).
pub const NUM_PREDEFINED_REACTIONS: usize = 307;

/// Error of a `rates` initialization routine: upstream returns `ierr /= 0`
/// or stops in `mesa_error`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RatesInitError {
    /// Upstream routine.
    pub routine: &'static str,
    /// What failed, with upstream's message where it prints one.
    pub message: String,
}

impl RatesInitError {
    pub(crate) fn new(
        routine: &'static str,
        message: impl Into<String>,
    ) -> Self {
        Self {
            routine,
            message: message.into(),
        }
    }
}

impl fmt::Display for RatesInitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.routine, self.message)
    }
}

impl std::error::Error for RatesInitError {}

/// Directory settings of `const_def` that `rates` reads
/// (`const/public/const_def.f90`, set by `const_init`), plus the directory
/// a relative path is opened in (the process working directory upstream).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MesaDirs {
    /// `mesa_data_dir` (`$MESA_DIR/data`).
    pub mesa_data_dir: String,
    /// `mesa_caches_dir` (`$MESA_CACHES_DIR`, empty when unset).
    pub mesa_caches_dir: String,
    /// `mesa_temp_caches_dir`.
    pub mesa_temp_caches_dir: String,
    /// `use_mesa_temp_cache`.
    pub use_mesa_temp_cache: bool,
    /// Working directory relative paths are opened in.
    pub work_dir: PathBuf,
}

/// Fortran assignment to `character(len=n)`: truncate to `n` bytes; trailing
/// blanks carry no meaning, so they are dropped.
pub(crate) fn fchar(s: &str, n: usize) -> String {
    let b = s.as_bytes();
    let cut = &b[..b.len().min(n)];
    String::from_utf8_lossy(cut)
        .trim_end_matches(' ')
        .to_string()
}

/// Fortran `adjustl` followed by assignment to `character(len=n)`.
pub(crate) fn fadjustl(s: &str, n: usize) -> String {
    let t = s.trim_end_matches(' ');
    let lead = t.len() - t.trim_start_matches(' ').len();
    // adjustl moves the leading blanks to the end of the same-length string.
    let mut moved = t[lead..].to_string();
    moved.extend(std::iter::repeat_n(' ', lead));
    fchar(&moved, n)
}

/// A tabulated weak rate of `weak_reactions_tables(i)% t`
/// (`rates/public/rates_def.f90:204-232`).
#[derive(Debug, Clone, PartialEq)]
pub enum WeakRateTableEntry {
    /// `weaklib_rate_table` (`rates/private/weaklib_tables.f90:22-34`).
    Weaklib(WeaklibRateTable),
}

/// The `rates_def` module variables (and the module variables of
/// `reaclib_input`) that the initialization routines read and write.
///
/// Arrays are 0-based vectors whose entry `k - 1` is upstream's entry `k`.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct RatesState {
    /// `const_def` directories.
    pub dirs: MesaDirs,
    /// `rates_dir`.
    pub rates_dir: String,
    /// `rates_cache_dir`.
    pub rates_cache_dir: String,
    /// `rates_temp_cache_dir`.
    pub rates_temp_cache_dir: String,
    /// `rates_table_dir`.
    pub rates_table_dir: String,
    /// `weak_data_dir`.
    pub weak_data_dir: String,
    /// `reaclib_dir`.
    pub reaclib_dir: String,
    /// `reaclib_filename`.
    pub reaclib_filename: String,
    /// `rates_use_cache` (`.true.`).
    pub rates_use_cache: bool,
    /// `use_suzuki_tables` (`.false.`).
    pub use_suzuki_tables: bool,
    /// `weak_bicubic` (`.false.`).
    pub weak_bicubic: bool,
    /// `star_debugging_rates_flag`.
    pub star_debugging_rates_flag: bool,
    /// `have_finished_initialization`.
    pub have_finished_initialization: bool,

    /// `rates_reaction_id_max`.
    pub rates_reaction_id_max: usize,
    /// `reaction_Name(1:rates_reaction_id_max)`; `None` where upstream's
    /// entry was never assigned (a freshly grown entry on the `r ` path of
    /// `read_reaction_parameters`, `rates_initialize.f90:719-725`).
    pub reaction_name: Vec<Option<String>>,
    /// `reaction_Info`.
    pub reaction_info: Vec<String>,
    /// `reaction_categories`.
    pub reaction_categories: Vec<i32>,
    /// `reaction_is_reverse`.
    pub reaction_is_reverse: Vec<i32>,
    /// `reaction_reaclib_lo`.
    pub reaction_reaclib_lo: Vec<i32>,
    /// `reaction_reaclib_hi`.
    pub reaction_reaclib_hi: Vec<i32>,
    /// `reverse_reaction_id`.
    pub reverse_reaction_id: Vec<i32>,
    /// `reaction_screening_info(1:3, ir)`.
    pub reaction_screening_info: Vec<[i32; 3]>,
    /// `weak_reaction_info(1:2, ir)`.
    pub weak_reaction_info: Vec<[i32; 2]>,
    /// `reaction_ye_rho_exponents(1:2, ir)`.
    pub reaction_ye_rho_exponents: Vec<[i32; 2]>,
    /// `reaction_inputs(1:6, ir)`.
    pub reaction_inputs: Vec<[i32; 6]>,
    /// `reaction_outputs(1:8, ir)`.
    pub reaction_outputs: Vec<[i32; 8]>,
    /// `std_reaction_Qs`.
    pub std_reaction_qs: Vec<f64>,
    /// `std_reaction_neuQs`.
    pub std_reaction_neu_qs: Vec<f64>,
    /// `weak_lowT_rate`.
    pub weak_low_t_rate: Vec<f64>,
    /// `size(std_reaction_Qs)`: the allocated length of the reaction arrays,
    /// which decides when `increase_num_reactions` grows them.
    pub reaction_capacity: usize,
    /// `raw_rates_records(1:rates_reaction_id_max)`.
    pub raw_rates_records: Vec<RateTableInfo>,
    /// `reaction_names_dict`.
    pub reaction_names_dict: Option<IntegerDict>,
    /// `skip_warnings_dict`.
    pub skip_warnings_dict: Option<IntegerDict>,

    /// Rate-table temperature range (`rattab_*`).
    pub rattab: RattabRange,
    /// `reaclib_min_T9`.
    pub reaclib_min_t9: f64,

    /// `num_weak_reactions`.
    pub num_weak_reactions: usize,
    /// `weak_lhs_nuclide_id`.
    pub weak_lhs_nuclide_id: Vec<i32>,
    /// `weak_rhs_nuclide_id`.
    pub weak_rhs_nuclide_id: Vec<i32>,
    /// `weak_reaclib_id`.
    pub weak_reaclib_id: Vec<i32>,
    /// `weak_lhs_nuclide_name`.
    pub weak_lhs_nuclide_name: Vec<String>,
    /// `weak_rhs_nuclide_name`.
    pub weak_rhs_nuclide_name: Vec<String>,
    /// `weak_reactions_tables(i)% t`.
    pub weak_reactions_tables: Vec<Option<WeakRateTableEntry>>,
    /// `weak_reactions_dict`.
    pub weak_reactions_dict: Option<IntegerDict>,
    /// `num_weak_info_list_reactions`.
    pub num_weak_info_list_reactions: usize,
    /// `weak_info_list_halflife`.
    pub weak_info_list_halflife: Vec<f64>,
    /// `weak_info_list_Qneu`.
    pub weak_info_list_qneu: Vec<f64>,
    /// `weak_info_list_dict`.
    pub weak_info_list_dict: Option<IntegerDict>,
    /// `suzuki_lhs_nuclide_id` (`suzuki_tables.f90:31-36`).
    pub suzuki_lhs_nuclide_id: Vec<i32>,
    /// `suzuki_rhs_nuclide_id`.
    pub suzuki_rhs_nuclide_id: Vec<i32>,
    /// `suzuki_reaclib_id`: allocated and never set upstream (`None`).
    pub suzuki_reaclib_id: Vec<Option<i32>>,
    /// `suzuki_lhs_nuclide_name`.
    pub suzuki_lhs_nuclide_name: Vec<String>,
    /// `suzuki_rhs_nuclide_name`.
    pub suzuki_rhs_nuclide_name: Vec<String>,
    /// `suzuki_reactions_dict`.
    pub suzuki_reactions_dict: Option<IntegerDict>,
    /// `suzuki_reactions_tables(i)% t`.
    pub suzuki_reactions_tables: Vec<SuzukiRateTable>,

    /// `do_ecapture` (`.false.`).
    pub do_ecapture: bool,
    /// `ecapture_states_file`.
    pub ecapture_states_file: String,
    /// `ecapture_transitions_file`.
    pub ecapture_transitions_file: String,
    /// The special weak-rate tables `load_ecapture_data` reads
    /// (`rates/private/load_ecapture.f90`).
    pub ecapture: Option<crate::loader::EcaptureTables>,

    /// `reaclib` of `reaclib_input` (records `1:nreaclib`).
    pub reaclib: ReaclibData,
    /// `reaclib_rates` (`type(reaction_data)`, all fields).
    pub reaclib_rates: Option<ExtractedRates>,
}

impl RatesState {
    /// The module variables before `rates_init` runs, with their declared
    /// initial values.
    #[must_use]
    pub fn new(dirs: MesaDirs) -> Self {
        Self {
            dirs,
            rates_dir: String::new(),
            rates_cache_dir: String::new(),
            rates_temp_cache_dir: String::new(),
            rates_table_dir: String::new(),
            weak_data_dir: String::new(),
            reaclib_dir: String::new(),
            reaclib_filename: String::new(),
            rates_use_cache: true,
            use_suzuki_tables: false,
            weak_bicubic: false,
            star_debugging_rates_flag: false,
            have_finished_initialization: false,
            rates_reaction_id_max: 0,
            reaction_name: Vec::new(),
            reaction_info: Vec::new(),
            reaction_categories: Vec::new(),
            reaction_is_reverse: Vec::new(),
            reaction_reaclib_lo: Vec::new(),
            reaction_reaclib_hi: Vec::new(),
            reverse_reaction_id: Vec::new(),
            reaction_screening_info: Vec::new(),
            weak_reaction_info: Vec::new(),
            reaction_ye_rho_exponents: Vec::new(),
            reaction_inputs: Vec::new(),
            reaction_outputs: Vec::new(),
            std_reaction_qs: Vec::new(),
            std_reaction_neu_qs: Vec::new(),
            weak_low_t_rate: Vec::new(),
            reaction_capacity: 0,
            raw_rates_records: Vec::new(),
            reaction_names_dict: None,
            skip_warnings_dict: None,
            rattab: set_rattab_range(5.30102999566398, 10.301029995664),
            reaclib_min_t9: 0.0,
            num_weak_reactions: 0,
            weak_lhs_nuclide_id: Vec::new(),
            weak_rhs_nuclide_id: Vec::new(),
            weak_reaclib_id: Vec::new(),
            weak_lhs_nuclide_name: Vec::new(),
            weak_rhs_nuclide_name: Vec::new(),
            weak_reactions_tables: Vec::new(),
            weak_reactions_dict: None,
            num_weak_info_list_reactions: 0,
            weak_info_list_halflife: Vec::new(),
            weak_info_list_qneu: Vec::new(),
            weak_info_list_dict: None,
            suzuki_lhs_nuclide_id: Vec::new(),
            suzuki_rhs_nuclide_id: Vec::new(),
            suzuki_reaclib_id: Vec::new(),
            suzuki_lhs_nuclide_name: Vec::new(),
            suzuki_rhs_nuclide_name: Vec::new(),
            suzuki_reactions_dict: None,
            suzuki_reactions_tables: Vec::new(),
            do_ecapture: false,
            ecapture_states_file: String::new(),
            ecapture_transitions_file: String::new(),
            ecapture: None,
            reaclib: ReaclibData::default(),
            reaclib_rates: None,
        }
    }

    /// Path a Fortran `open(file=name)` reaches: `name` relative to the
    /// working directory.
    pub(crate) fn path(&self, name: &str) -> PathBuf {
        self.dirs.work_dir.join(name)
    }

    /// `open(..., status='old', action='read')` followed by reading the
    /// whole file; `None` where upstream's `iostat` is nonzero.
    pub(crate) fn open_old(&self, name: &str) -> Option<String> {
        let p = self.path(name);
        if !p.is_file() {
            return None;
        }
        std::fs::read(&p)
            .ok()
            .map(|b| String::from_utf8_lossy(&b).into_owned())
    }

    /// `open(..., status='old', form='unformatted')` read of a whole file.
    pub(crate) fn open_old_bytes(&self, name: &str) -> Option<Vec<u8>> {
        let p = self.path(name);
        if !p.is_file() {
            return None;
        }
        std::fs::read(&p).ok()
    }

    /// `open(..., action='write', form='unformatted')` and write: `ios /= 0`
    /// (returned as `false`) when the file cannot be created.
    pub(crate) fn write_file(&self, name: &str, bytes: &[u8]) -> bool {
        std::fs::write(self.path(name), bytes).is_ok()
    }

    /// `set_rates_cache_dir` (`rates/public/rates_def.f90:871-890`).
    ///
    /// # Errors
    /// Where `mkdir` fails, upstream stops in `mesa_error`
    /// (`utils/public/utils_lib.f90:851-864`).
    pub fn set_rates_cache_dir(
        &mut self,
        rates_cache_dir_in: &str,
    ) -> Result<(), RatesInitError> {
        self.rates_dir = fchar(
            &format!("{}/rates_data", self.dirs.mesa_data_dir.trim_end()),
            1000,
        );
        if !rates_cache_dir_in.trim_end().is_empty() {
            self.rates_cache_dir = fchar(rates_cache_dir_in, 1000);
        } else if !self.dirs.mesa_caches_dir.trim_end().is_empty() {
            self.rates_cache_dir = fchar(
                &format!(
                    "{}/rates_cache",
                    self.dirs.mesa_caches_dir.trim_end()
                ),
                1000,
            );
        } else {
            self.rates_cache_dir =
                fchar(&format!("{}/cache", self.rates_dir), 1000);
        }
        if self.rates_use_cache {
            self.mkdir(&self.rates_cache_dir.clone())?;
        }
        self.rates_temp_cache_dir = fchar(
            &format!(
                "{}/rates_cache",
                self.dirs.mesa_temp_caches_dir.trim_end()
            ),
            1000,
        );
        if self.dirs.use_mesa_temp_cache {
            self.mkdir(&self.rates_temp_cache_dir.clone())?;
        }
        Ok(())
    }

    /// `mkdir` (`utils/public/utils_lib.f90:851-864`, `mkdir_p`).
    fn mkdir(&self, folder: &str) -> Result<(), RatesInitError> {
        std::fs::create_dir_all(self.path(folder)).map_err(|e| {
            RatesInitError::new(
                "mkdir",
                format!("mkdir failed for {folder}: {e}"),
            )
        })
    }

    /// `weaklib_init` (`rates/public/rates_def.f90:996-1003`).
    pub fn weaklib_init(&mut self) {
        self.weak_data_dir = fchar(
            &format!("{}/rates_data", self.dirs.mesa_data_dir.trim_end()),
            256,
        );
        self.weak_reactions_dict = None;
        self.weak_info_list_dict = None;
    }

    /// `reaclib_init` (`rates/public/rates_def.f90:1072-1080`).
    pub fn reaclib_init(&mut self, jina_reaclib_filename: &str) {
        self.reaclib_dir = fchar(
            &format!("{}/rates_data", self.dirs.mesa_data_dir.trim_end()),
            256,
        );
        self.reaclib_filename = fchar(jina_reaclib_filename, 256);
        if self.reaclib_filename.is_empty() {
            self.reaclib_filename =
                "jina_reaclib_results_20171020_default".to_string();
        }
    }

    /// `do_start_rates_def_init` (`rates/public/rates_def.f90:1137-1148`).
    pub fn do_start_rates_def_init(&mut self) {
        self.rattab = set_rattab_range(5.30102999566398, 10.301029995664);
        self.reaclib_min_t9 = 1e-2;
    }

    /// `start_rates_def_init` (`rates/public/rates_def.f90:893-913`).
    ///
    /// # Errors
    /// As [`Self::create_skip_warnings_dict`].
    pub fn start_rates_def_init(&mut self) -> Result<(), RatesInitError> {
        self.star_debugging_rates_flag = false;
        self.create_skip_warnings_dict()?;
        let mut dict = IntegerDict::new();
        for i in 1..=self.rates_reaction_id_max {
            let name = self.reaction_name_at(i)?;
            dict.define(&name, i64::try_from(i).unwrap_or(i64::MAX));
        }
        self.reaction_names_dict = Some(dict);
        self.do_start_rates_def_init();
        Ok(())
    }

    /// `reaction_Name(i)`, an error where upstream reads an entry it never
    /// assigned.
    ///
    /// # Errors
    /// [`RatesInitError`] for an unassigned entry (undefined upstream:
    /// uninitialized `character` memory, deferred-issue draft in the P5
    /// report).
    pub fn reaction_name_at(&self, i: usize) -> Result<String, RatesInitError> {
        self.reaction_name
            .get(i.wrapping_sub(1))
            .cloned()
            .flatten()
            .ok_or_else(|| {
                RatesInitError::new(
                    "reaction_Name",
                    format!(
                        "reaction_Name({i}) is read but was never assigned \
                         (uninitialized after grow_reactions_arrays, \
                         rates_initialize.f90:1314-1319)"
                    ),
                )
            })
    }

    /// `create_skip_warnings_dict` (`rates/public/rates_def.f90:916-973`):
    /// `skip_warnings.list` from the working directory, else from
    /// `rates_dir`.
    ///
    /// # Errors
    /// `failed to open file`, a token that is not a name (`ierr = -1`), or an
    /// empty list (`integer_dict_create_hash` on an unassociated dict).
    pub fn create_skip_warnings_dict(&mut self) -> Result<(), RatesInitError> {
        self.skip_warnings_dict = None;
        let list_filename = "skip_warnings.list";
        let text = if let Some(t) = self.open_old(list_filename) {
            t
        } else {
            let filename = format!("{}/{list_filename}", self.rates_dir);
            self.open_old(&filename).ok_or_else(|| {
                RatesInitError::new(
                    "create_skip_warnings_dict",
                    format!("failed to open file {list_filename}"),
                )
            })?
        };
        // `character (len=256) :: buffer, string` (`rates_def.f90:921`).
        let mut tok = Tokenizer::with_lengths(&text, 256, 256);
        let mut dict: Option<IntegerDict> = None;
        loop {
            match tok.next_token() {
                Token::Eof => break,
                Token::Name(s) => {
                    dict.get_or_insert_with(IntegerDict::new).define(&s, 1);
                }
                other => {
                    self.skip_warnings_dict = dict;
                    return Err(RatesInitError::new(
                        "create_skip_warnings_dict",
                        format!("expected a name token, got {other:?}"),
                    ));
                }
            }
        }
        let Some(mut d) = dict else {
            return Err(RatesInitError::new(
                "create_skip_warnings_dict",
                "FATAL ERROR: create_skip_warnings_dict failed",
            ));
        };
        d.create_hash().map_err(|e| {
            RatesInitError::new(
                "create_skip_warnings_dict",
                format!("FATAL ERROR: create_skip_warnings_dict failed: {e}"),
            )
        })?;
        self.skip_warnings_dict = Some(d);
        Ok(())
    }

    /// `get_rates_reaction_id` (`rates/public/rates_def.f90:1178-1185`):
    /// 0 when the name is not in `reaction_names_dict`.
    #[must_use]
    pub fn get_rates_reaction_id(&self, reaction_name: &str) -> usize {
        self.reaction_names_dict
            .as_ref()
            .and_then(|d| d.lookup(reaction_name))
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0)
    }

    /// `reaclib_index` (`rates/public/rates_def.f90:976-983`).
    #[must_use]
    pub fn reaclib_index(&self, handle: &str) -> usize {
        self.reaclib_rates
            .as_ref()
            .and_then(|r| r.data.reaction_dict.as_ref())
            .and_then(|d| d.lookup(handle))
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0)
    }

    /// `reaclib_reverse` (`rates/public/rates_def.f90:986-993`).
    #[must_use]
    pub fn reaclib_reverse(&self, handle: &str) -> usize {
        self.reaclib_rates
            .as_ref()
            .and_then(|r| r.data.reverse_dict.as_ref())
            .and_then(|d| d.lookup(handle))
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0)
    }

    /// `do_get_weak_rate_id` (`rates/public/rates_def.f90:1202-1219`).
    #[must_use]
    pub fn do_get_weak_rate_id(&self, lhs: &str, rhs: &str) -> usize {
        let key = weak_key_adjustl(lhs, rhs);
        self.weak_reactions_dict
            .as_ref()
            .and_then(|d| d.lookup(&key))
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0)
    }

    /// `do_get_weak_info_list_id` (`rates/public/rates_def.f90:1222-1240`).
    #[must_use]
    pub fn do_get_weak_info_list_id(&self, lhs: &str, rhs: &str) -> usize {
        let key = weak_key_adjustl(lhs, rhs);
        self.weak_info_list_dict
            .as_ref()
            .and_then(|d| d.lookup(&key))
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0)
    }

    /// `chem_get_iso_id` on a name held in `character(len=iso_name_length)`.
    pub(crate) fn chem_get_iso_id(
        nuclides: &NuclideCatalog,
        name: &str,
    ) -> i32 {
        nuclides
            .get_nuclide_index(name)
            .and_then(|v| i32::try_from(v).ok())
            .unwrap_or(-1)
    }

    /// The path of `name` as upstream's `open` sees it.
    #[must_use]
    pub fn resolve(&self, name: &str) -> PathBuf {
        self.path(name)
    }

    /// Whether `p` exists (for callers that mirror an `inquire`).
    #[must_use]
    pub fn exists(p: &Path) -> bool {
        p.exists()
    }
}

/// `create_weak_dict_key` (`rates/public/rates_def.f90:1195-1199`) on
/// `character(len=iso_name_length)` arguments.
#[must_use]
pub fn create_weak_dict_key(weak_lhs: &str, weak_rhs: &str) -> String {
    format!(
        "{} {}",
        fchar(weak_lhs, ISO_NAME_LENGTH),
        fchar(weak_rhs, ISO_NAME_LENGTH)
    )
}

/// The key `do_get_weak_rate_id` and `do_get_weak_info_list_id` build:
/// `adjustl` into `character(len=iso_name_length)`, then
/// `create_weak_dict_key`.
fn weak_key_adjustl(lhs: &str, rhs: &str) -> String {
    create_weak_dict_key(
        &fadjustl(lhs, ISO_NAME_LENGTH),
        &fadjustl(rhs, ISO_NAME_LENGTH),
    )
}

#[cfg(test)]
#[path = "../unit_tests/inline/rates_state.rs"]
mod tests;
