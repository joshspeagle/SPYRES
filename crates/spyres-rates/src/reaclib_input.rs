// SPDX-License-Identifier: GPL-3.0-or-later
//! REACLIB text parser and reaction extraction of MESA `rates`
//! (`rates/private/reaclib_input.f90`, `#1301`).
//!
//! [`do_read_reaclib`] parses the JINA REACLIB file into [`ReaclibData`];
//! [`extract_rates_from_reaclib`] selects the rates that involve the nuclides
//! of a network and builds the [`ReactionData`] table. Upstream keeps both in
//! module variables; here the inputs are arguments and the result is
//! returned. The file open and the binary cache of `do_read_reaclib` are in
//! [`crate::rates_state`].

use std::fmt;

use spyres_chem::{
    get_nuclide_index_in_set, NuclideCatalog, NuclideEntry, NuclideSetEntry,
};
use spyres_math::str_to_double;
use spyres_utils::IntegerDict;

use crate::rates_api::{
    assign_weights, get_reaction_handle, get_reverse_reaction_handle,
    set_up_network_information, NetworkInformation,
};
use crate::reaction_parameters::WeakInfoEntry;

/// `max_nreaclib` (`rates_def.f90:40`).
pub const MAX_NREACLIB: usize = 100_000;
/// `max_species_per_reaction` (`rates_def.f90:41`).
pub const MAX_SPECIES_PER_REACTION: usize = 6;
/// `ncoefficients` (`rates_def.f90:42`).
pub const NCOEFFICIENTS: usize = 7;
/// `Nin` (`rates_def.f90:70`), indexed by chapter - 1.
pub const NIN: [usize; 11] = [1, 1, 1, 2, 2, 2, 2, 3, 3, 4, 1];
/// `Nout` (`rates_def.f90:71`), indexed by chapter - 1.
pub const NOUT: [usize; 11] = [1, 2, 3, 1, 2, 3, 4, 1, 2, 2, 4];

// Chapter numbers (`rates_def.f90:56-67`).
const R_ONE_ONE: i32 = 1;
const R_ONE_TWO: i32 = 2;
const R_ONE_THREE: i32 = 3;
const R_TWO_ONE: i32 = 4;
const R_TWO_TWO: i32 = 5;
const R_TWO_THREE: i32 = 6;
const R_THREE_ONE: i32 = 8;
const R_THREE_TWO: i32 = 9;
const R_ONE_FOUR: i32 = 11;

// Reaction categories (`chem_def.f90`, 1-based indices into `category_name`).
pub(crate) const IPP: i32 = 1;
pub(crate) const ICNO: i32 = 2;
const I3ALF: i32 = 3;
pub(crate) const I_BURN_C: i32 = 4;
pub(crate) const I_BURN_N: i32 = 5;
pub(crate) const I_BURN_O: i32 = 6;
pub(crate) const I_BURN_NE: i32 = 7;
pub(crate) const I_BURN_NA: i32 = 8;
pub(crate) const I_BURN_MG: i32 = 9;
pub(crate) const I_BURN_SI: i32 = 10;
pub(crate) const I_BURN_S: i32 = 11;
pub(crate) const I_BURN_AR: i32 = 12;
pub(crate) const I_BURN_CA: i32 = 13;
pub(crate) const I_BURN_TI: i32 = 14;
pub(crate) const I_BURN_CR: i32 = 15;
pub(crate) const I_BURN_FE: i32 = 16;
pub(crate) const ICC: i32 = 17;
pub(crate) const ICO: i32 = 18;
pub(crate) const IOO: i32 = 19;
pub(crate) const IPHOTO: i32 = 21;
pub(crate) const IOTHER: i32 = 24;

/// `max_weaklib_rates` (`reaclib_input.f90:253`).
const MAX_WEAKLIB_RATES: usize = 1000;

/// Error of the REACLIB parser and extraction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReaclibInputError {
    /// `str_to_double` failed or a record is malformed; upstream calls
    /// `mesa_error` (`reaclib_input.f90:136-168`).
    BadRecord {
        /// 1-based record number.
        record: usize,
        /// What failed.
        what: &'static str,
    },
    /// The file ends inside a record. Upstream's `read(..., err=100)` does not
    /// branch on end of file, so it goes on with unset variables
    /// (`reaclib_input.f90:125-130`; deferred issue #1446).
    TruncatedRecord {
        /// 1-based record number.
        record: usize,
    },
    /// A chapter outside `1..=11` indexes `Nin`/`Nout` out of bounds
    /// (`reaclib_input.f90:312-313`, `:489-490`; deferred issue #1445).
    BadChapter {
        /// 1-based record number.
        record: usize,
        /// The chapter read.
        chapter: i32,
    },
    /// More than `max_weaklib_rates` weaklib reactions: upstream writes past
    /// the end of `r% weaklib_ids` (`reaclib_input.f90:278-279`; deferred issue
    /// #1447).
    TooManyWeaklibRates,
    /// `problem in reaclib_input: failed to find` (`:339-343`).
    WeaklibIdNotFound(usize),
    /// A nuclide id outside the catalog, or one the set lookup did not find
    /// where upstream uses it (`pspecies(1:2,count)` of a weaklib rate,
    /// `reaclib_input.f90:282-290`; deferred issue #1448).
    UnknownNuclide(i32),
    /// The handle builder failed.
    Handle(String),
}

impl fmt::Display for ReaclibInputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadRecord { record, what } => {
                write!(f, "REACLIB record {record}: {what}")
            }
            Self::TruncatedRecord { record } => {
                write!(f, "REACLIB file ends inside record {record}")
            }
            Self::BadChapter { record, chapter } => {
                write!(f, "REACLIB record {record}: chapter {chapter}")
            }
            Self::TooManyWeaklibRates => {
                write!(f, "more than {MAX_WEAKLIB_RATES} weaklib rates")
            }
            Self::WeaklibIdNotFound(i) => {
                write!(f, "problem in reaclib_input: failed to find {i}")
            }
            Self::UnknownNuclide(i) => write!(f, "unknown nuclide id {i}"),
            Self::Handle(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for ReaclibInputError {}

/// `type reaclib_data` (`rates_def.f90:74-82`), one entry per record.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ReaclibData {
    /// `chapter(i)`.
    pub chapter: Vec<i32>,
    /// `species(1:6, i)`; trailing blanks removed, leading blanks kept.
    pub species: Vec<[String; MAX_SPECIES_PER_REACTION]>,
    /// `label(i)`.
    pub label: Vec<String>,
    /// `reaction_flag(i)`.
    pub reaction_flag: Vec<char>,
    /// `reverse_flag(i)`.
    pub reverse_flag: Vec<char>,
    /// `Qvalue(i)`.
    pub qvalue: Vec<f64>,
    /// `coefficients(1:7, i)`.
    pub coefficients: Vec<[f64; NCOEFFICIENTS]>,
}

/// `line(i:j)` of a record padded with blanks (`character(len=256) :: buf`).
fn field(rec: &[u8], i: usize, j: usize) -> String {
    let mut s = String::new();
    for k in i..=j {
        s.push(char::from(rec.get(k - 1).copied().unwrap_or(b' ')));
    }
    s
}

/// Formatted read `(i2)` of a record: `None` on a read error.
fn read_i2(rec: &[u8]) -> Option<i32> {
    let s = field(rec, 1, 2);
    let t = s.trim();
    if t.is_empty() {
        return Some(0);
    }
    t.parse::<i32>().ok()
}

/// `do_read_reaclib` (`reaclib_input.f90:76-220`) on the text of the file.
///
/// Upstream reads at most [`MAX_NREACLIB`] records and treats a failed
/// chapter read as the end of the file (`:121-124`).
///
/// # Errors
/// [`ReaclibInputError`] where upstream calls `mesa_error`.
pub fn do_read_reaclib(text: &str) -> Result<ReaclibData, ReaclibInputError> {
    let mut d = ReaclibData {
        chapter: Vec::new(),
        species: Vec::new(),
        label: Vec::new(),
        reaction_flag: Vec::new(),
        reverse_flag: Vec::new(),
        qvalue: Vec::new(),
        coefficients: Vec::new(),
    };
    let mut lines = text.split_terminator('\n');
    for i in 1..=MAX_NREACLIB {
        let Some(l0) = lines.next() else { break };
        let Some(chapter) = read_i2(l0.as_bytes()) else {
            break;
        };
        let l1 = lines
            .next()
            .ok_or(ReaclibInputError::TruncatedRecord { record: i })?
            .as_bytes();
        // `(5x,6a5,8x,a4,a1,a1,3x,a12)`
        let mut sp: [String; MAX_SPECIES_PER_REACTION] = Default::default();
        for (k, slot) in sp.iter_mut().enumerate() {
            let a = field(l1, 6 + 5 * k, 10 + 5 * k);
            *slot = a.trim_end_matches(' ').to_string();
        }
        let label = field(l1, 44, 47).trim_end_matches(' ').to_string();
        let flag = field(l1, 48, 48).chars().next().unwrap_or(' ');
        let rflag = field(l1, 49, 49).chars().next().unwrap_or(' ');
        let qstr = field(l1, 53, 64);
        let q =
            str_to_double(&qstr).map_err(|_| ReaclibInputError::BadRecord {
                record: i,
                what: "Qvalue",
            })?;
        for s in &mut sp {
            let adj = s.trim_start_matches(' ');
            match adj {
                "p" => *s = "h1".to_string(),
                "n" => *s = "neut".to_string(),
                "d" => *s = "h2".to_string(),
                "t" => *s = "h3".to_string(),
                "al-6" => *s = "al26-1".to_string(),
                "al*6" => *s = "al26-2".to_string(),
                _ => {}
            }
        }
        let l2 = lines
            .next()
            .ok_or(ReaclibInputError::TruncatedRecord { record: i })?
            .as_bytes();
        let l3 = lines
            .next()
            .ok_or(ReaclibInputError::TruncatedRecord { record: i })?
            .as_bytes();
        let mut c = [0.0_f64; NCOEFFICIENTS];
        let spans = [
            (l2, 1, 13, 0),
            (l2, 14, 26, 1),
            (l2, 27, 39, 2),
            (l2, 40, 52, 3),
            (l3, 1, 13, 4),
            (l3, 14, 26, 5),
            (l3, 27, 39, 6),
        ];
        for (rec, a, b, k) in spans {
            c[k] = str_to_double(&field(rec, a, b)).map_err(|_| {
                ReaclibInputError::BadRecord {
                    record: i,
                    what: "coefficient",
                }
            })?;
        }
        d.chapter.push(chapter);
        d.species.push(sp);
        d.label.push(label);
        d.reaction_flag.push(flag);
        d.reverse_flag.push(rflag);
        d.qvalue.push(q);
        d.coefficients.push(c);
    }
    Ok(d)
}

/// `type reaction_data` fields written by `extract_rates_from_reaclib`
/// (`rates_def.f90:85-113`); entry `i - 1` is reaction `i`.
#[derive(Debug, Clone, PartialEq)]
pub struct ReactionData {
    /// `num_from_weaklib`.
    pub num_from_weaklib: usize,
    /// `weaklib_ids(1:num_from_weaklib)`.
    pub weaklib_ids: Vec<usize>,
    /// `also_in_reaclib(1:num_from_weaklib)`.
    pub also_in_reaclib: Vec<bool>,
    /// `reaction_handle(i)`.
    pub reaction_handle: Vec<String>,
    /// `reverse_handle(i)`.
    pub reverse_handle: Vec<String>,
    /// `category(i)`.
    pub category: Vec<i32>,
    /// `chapter(i)`.
    pub chapter: Vec<i32>,
    /// `pspecies(1:6, i)`, 1-based `chem_id` (0 unused, -1 not found).
    pub pspecies: Vec<[i32; MAX_SPECIES_PER_REACTION]>,
    /// `reaction_flag(i)`; blanks are replaced by `'-'` at the end.
    pub reaction_flag: Vec<char>,
    /// `coefficients(1:7, i)`.
    pub coefficients: Vec<[f64; NCOEFFICIENTS]>,
    /// `Q(i)` (MeV).
    pub q: Vec<f64>,
    /// `Qneu(i)` (MeV).
    pub qneu: Vec<f64>,
    /// `reaction_dict`: handle -> index (`reaclib_input.f90:600-615`).
    pub reaction_dict: Option<IntegerDict>,
    /// `reverse_dict`: reverse handle -> index.
    pub reverse_dict: Option<IntegerDict>,
}

impl ReactionData {
    /// `nreactions`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.reaction_handle.len()
    }

    /// Whether no reaction was extracted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.reaction_handle.is_empty()
    }
}

fn entry(
    nuclides: &NuclideCatalog,
    id: i32,
) -> Result<&NuclideEntry, ReaclibInputError> {
    usize::try_from(id)
        .ok()
        .and_then(|u| nuclides.get_by_id(u))
        .ok_or(ReaclibInputError::UnknownNuclide(id))
}

/// `get_weaklib_name` (`reaclib_input.f90:640-650`).
fn get_weaklib_name(e: &NuclideEntry) -> &str {
    if e.z == 0 {
        "neut"
    } else if e.z == 1 && e.n == 0 {
        "h1"
    } else {
        &e.name
    }
}

/// `neutrino_Q` (`reaclib_input.f90:655-667`): Fowler, Caughlan and
/// Zimmerman (1975), eq. (1); `b1`, `b2` are binding energies (MeV).
#[must_use]
pub fn neutrino_q(b1: f64, b2: f64) -> f64 {
    let mut sum = b2 - b1 - 0.782 - 1.022;
    sum = 1.0 + sum / 0.511;
    let sum2 = sum * sum;
    (0.5 * sum
        * 0.511
        * (1.0 - 1.0 / sum2)
        * (1.0 - 1.0 / (4.0 * sum) - 1.0 / (9.0 * sum2)))
        .abs()
}

fn handle_err(e: &crate::types::RatesError) -> ReaclibInputError {
    ReaclibInputError::Handle(e.to_string())
}

/// Category of reaction `i` (`reaclib_input.f90:490-598`).
#[allow(clippy::too_many_lines)]
fn category_of(chapter: i32, handle: &str, max_lhs_z: i64, min_z: i64) -> i32 {
    let mut cat = -1;
    if chapter == R_ONE_ONE {
        if min_z > 0 {
            if max_lhs_z <= 5 {
                cat = IPP;
            } else if max_lhs_z <= 10 {
                cat = ICNO;
            }
        }
    } else if chapter == R_TWO_ONE || chapter == R_TWO_TWO {
        cat = match handle {
            "r_he4_c12_to_o16" | "r_c12_ag_o16" => I_BURN_C,
            "r_o16_ag_ne20" | "r_he4_o16_to_ne20" => I_BURN_O,
            "r_c12_c12_to_mg24"
            | "r_c12_c12_to_he4_ne20"
            | "r_c12_c12_to_p_na23" => ICC,
            "r_c12_o16_to_si28"
            | "r_c12_o16_to_he4_mg24"
            | "r_c12_o16_to_p_al27" => ICO,
            "r_o16_o16_to_s32"
            | "r_o16_o16_to_he4_si28"
            | "r_o16_o16_to_p_p31" => IOO,
            _ => {
                if min_z > 0 && max_lhs_z <= 5 {
                    IPP
                } else if min_z > 0 && max_lhs_z <= 9 {
                    ICNO
                } else {
                    -1
                }
            }
        };
    } else if chapter == R_TWO_THREE {
        if min_z > 0 && max_lhs_z <= 5 {
            cat = IPP;
        }
    } else if chapter == R_THREE_ONE {
        if handle == "r_he4_he4_he4_to_c12" {
            cat = I3ALF;
        }
    } else if chapter == R_THREE_TWO {
        if handle == "r_h1_h1_he4_to_he3_he3" {
            cat = IPP;
        }
    } else if chapter == R_ONE_TWO
        || chapter == R_ONE_THREE
        || chapter == R_ONE_FOUR
    {
        cat = if handle == "r_b8_to_he4_he4" {
            IPP
        } else {
            IPHOTO
        };
    }
    if cat == -1 {
        cat = if max_lhs_z <= 5 {
            if min_z > 0 {
                IPP
            } else {
                IOTHER
            }
        } else if max_lhs_z <= 6 {
            I_BURN_C
        } else if max_lhs_z <= 7 {
            I_BURN_N
        } else if max_lhs_z <= 8 {
            I_BURN_O
        } else if max_lhs_z <= 10 {
            I_BURN_NE
        } else if max_lhs_z <= 11 {
            I_BURN_NA
        } else if max_lhs_z <= 12 {
            I_BURN_MG
        } else if max_lhs_z <= 14 {
            I_BURN_SI
        } else if max_lhs_z <= 16 {
            I_BURN_S
        } else if max_lhs_z <= 18 {
            I_BURN_AR
        } else if max_lhs_z <= 20 {
            I_BURN_CA
        } else if max_lhs_z <= 22 {
            I_BURN_TI
        } else if max_lhs_z <= 24 {
            I_BURN_CR
        } else if max_lhs_z <= 28 {
            I_BURN_FE
        } else {
            IOTHER
        };
    }
    cat
}

/// `extract_rates_from_reaclib` (`reaclib_input.f90:223-636`).
///
/// * `set`: `generate_nuclide_set` of the network's nuclide names.
/// * `weak_rate_id(lhs, rhs)`: `do_get_weak_rate_id` (0 if absent).
/// * `weak_info(lhs, rhs)`: `do_get_weak_info_list_id` with the entry it
///   indexes (`None` for 0).
///
/// # Errors
/// [`ReaclibInputError`] where upstream stops or writes out of bounds.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
pub fn extract_rates_from_reaclib<W, I>(
    reaclib: &ReaclibData,
    nuclides: &NuclideCatalog,
    set: &[NuclideSetEntry],
    use_weaklib: bool,
    weak_rate_id: W,
    weak_info: I,
) -> Result<ReactionData, ReaclibInputError>
where
    W: Fn(&str, &str) -> usize,
    I: Fn(&str, &str) -> Option<WeakInfoEntry>,
{
    let mut r = ReactionData {
        num_from_weaklib: 0,
        weaklib_ids: Vec::new(),
        also_in_reaclib: Vec::new(),
        reaction_handle: Vec::new(),
        reverse_handle: Vec::new(),
        category: Vec::new(),
        chapter: Vec::new(),
        pspecies: Vec::new(),
        reaction_flag: Vec::new(),
        coefficients: Vec::new(),
        q: Vec::new(),
        qneu: Vec::new(),
        reaction_dict: None,
        reverse_dict: None,
    };
    let index_in_set = |name: &str| -> Result<i32, ReaclibInputError> {
        get_nuclide_index_in_set(name, set)
            .map_err(|e| ReaclibInputError::Handle(e.to_string()))
            .map(|o| o.map_or(-1, |v| v as i32))
    };
    let names_of = |ps: &[i32]| -> Result<Vec<String>, ReaclibInputError> {
        ps.iter()
            .map(|&id| entry(nuclides, id).map(|e| e.name.clone()))
            .collect()
    };

    if use_weaklib {
        let rows = nuclides.entries();
        for ei in rows {
            for ej in rows {
                if ei.z + ei.n != ej.z + ej.n {
                    continue;
                }
                if ei.z.abs_diff(ej.z) != 1 {
                    continue;
                }
                let name_i = get_weaklib_name(ei);
                let name_j = get_weaklib_name(ej);
                let indx = weak_rate_id(name_i, name_j);
                if indx == 0 {
                    continue;
                }
                if r.reaction_handle.len() + 1 > MAX_WEAKLIB_RATES {
                    return Err(ReaclibInputError::TooManyWeaklibRates);
                }
                let mut ps = [0_i32; MAX_SPECIES_PER_REACTION];
                ps[0] = index_in_set(name_i)?;
                ps[1] = index_in_set(name_j)?;
                let names = names_of(&ps[..2])?;
                let handle = get_reaction_handle(
                    &[names[0].as_str()],
                    &[names[1].as_str()],
                    ' ',
                )
                .map_err(|e| handle_err(&e))?;
                r.weaklib_ids.push(indx);
                r.also_in_reaclib.push(false);
                r.chapter.push(1);
                r.pspecies.push(ps);
                let mut c = [0.0; NCOEFFICIENTS];
                c[0] = -99.0;
                r.coefficients.push(c);
                r.reaction_handle.push(handle);
                r.reverse_handle.push(String::new());
                r.q.push(0.0);
                r.qneu.push(0.0);
                r.reaction_flag.push('w');
                r.category.push(0);
            }
        }
    }

    let weaklib_count = r.reaction_handle.len();
    let mut rate_ipp = 0usize;
    let mut rate_ipep = 0usize;
    let _ = (&mut rate_ipp, &mut rate_ipep);

    'loop_over_rates: for i in 0..reaclib.chapter.len() {
        let mut include_this_rate = true;
        let mut pspecies = [0_i32; MAX_SPECIES_PER_REACTION];
        let chapter = reaclib.chapter[i];
        let cidx = usize::try_from(chapter - 1)
            .ok()
            .filter(|&c| c < NIN.len())
            .ok_or(ReaclibInputError::BadChapter {
                record: i + 1,
                chapter,
            })?;
        let num_in = NIN[cidx];
        let num_out = NOUT[cidx];
        let nt = num_in + num_out;
        for j in 0..nt {
            let l = index_in_set(&reaclib.species[i][j])?;
            if l == -1 {
                include_this_rate = false;
                break;
            }
            pspecies[j] = l;
        }

        let is_weak = use_weaklib && num_in == 1 && num_out == 1;

        if include_this_rate && !is_weak {
            let mut sum_in = 0.0_f64;
            for &id in &pspecies[..num_in] {
                sum_in += entry(nuclides, id)?.binding_energy;
            }
            let mut sum_out = 0.0_f64;
            for &id in &pspecies[num_in..nt] {
                sum_out += entry(nuclides, id)?.binding_energy;
            }
            if sum_in - sum_out > 0.0 {
                continue 'loop_over_rates;
            }
        }
        if !include_this_rate {
            continue;
        }

        if is_weak {
            let name1 = reaclib.species[i][0].trim_start_matches(' ');
            let name2 = reaclib.species[i][1].trim_start_matches(' ');
            let mut indx = weak_rate_id(name1, name2);
            let mut already = indx != 0;
            if !already {
                indx = weak_rate_id(name2, name1);
                already = indx != 0;
            }
            if already {
                let found = (0..weaklib_count)
                    .find(|&j| r.weaklib_ids[j] == indx)
                    .ok_or(ReaclibInputError::WeaklibIdNotFound(indx))?;
                r.coefficients[found] = reaclib.coefficients[i];
                r.also_in_reaclib[found] = true;
                continue 'loop_over_rates;
            }
        }

        let count = r.reaction_handle.len() + 1;
        r.chapter.push(chapter);
        r.pspecies.push(pspecies);
        let mut flag = reaclib.reaction_flag[i];
        r.coefficients.push(reaclib.coefficients[i]);
        // mark the ec rates so they'll get an extra factor of Ye*Rho
        let label = reaclib.label[i].trim_start_matches(' ');
        if label.starts_with("ec") {
            flag = 'e';
        }
        r.reaction_flag.push(flag);
        let names = names_of(&pspecies[..nt])?;
        let ins: Vec<&str> =
            names[..num_in].iter().map(String::as_str).collect();
        let outs: Vec<&str> =
            names[num_in..].iter().map(String::as_str).collect();
        let handle = get_reaction_handle(&ins, &outs, flag)
            .map_err(|e| handle_err(&e))?;
        let reverse = if flag == 'e' || flag == 'w' {
            String::new()
        } else {
            get_reverse_reaction_handle(&ins, &outs)
                .map_err(|e| handle_err(&e))?
        };

        let mut q_total = 0.0_f64;
        for (j, &l) in pspecies[..nt].iter().enumerate() {
            let q = nuclides
                .get_q(usize::try_from(l).unwrap_or(0))
                .map_err(|_| ReaclibInputError::UnknownNuclide(l))?;
            if j < num_in {
                q_total -= q;
            } else {
                q_total += q;
            }
        }

        let mut qneu = 0.0_f64;
        if handle == "r_b8_to_he4_he4" {
            qneu = 0.6735e1;
        } else if handle == "r_h1_he3_to_he4" {
            qneu = 9.628;
        } else if handle == "r_h1_h1_ec_h2" {
            rate_ipep = count;
            qneu = 1.445;
        } else if handle == "r_h1_h1_wk_h2" {
            rate_ipp = count;
            qneu = 0.2668;
        } else if handle == "r_he3_ec_h3" {
            qneu = 10.0;
        } else if reaclib.reaction_flag[i] == 'w' {
            let name1 = reaclib.species[i][0].as_str();
            let name2 = match num_out {
                1 => reaclib.species[i][1].as_str(),
                2 => reaclib.species[i][2].as_str(),
                _ => "",
            };
            if let Some(w) = weak_info(
                name1.trim_start_matches(' '),
                name2.trim_start_matches(' '),
            ) {
                qneu = w.qneu;
            }
        }
        r.reaction_handle.push(handle);
        r.reverse_handle.push(reverse);
        r.q.push(q_total);
        r.qneu.push(qneu);
        r.category.push(0);
    }
    let _ = (rate_ipp, rate_ipep);

    r.num_from_weaklib = weaklib_count;
    for i in 0..r.reaction_handle.len() {
        let chapter = r.chapter[i];
        let cidx = usize::try_from(chapter - 1)
            .ok()
            .filter(|&c| c < NIN.len())
            .ok_or(ReaclibInputError::BadChapter {
                record: i + 1,
                chapter,
            })?;
        let num_in = NIN[cidx];
        let num_out = NOUT[cidx];
        let mut max_lhs_z: i64 = -1;
        for &id in &r.pspecies[i][..num_in] {
            let z = entry(nuclides, id)?.z;
            max_lhs_z = max_lhs_z.max(i64::try_from(z).unwrap_or(i64::MAX));
        }
        let mut min_z: i64 = 999_999;
        for &id in &r.pspecies[i][..num_in + num_out] {
            let z = entry(nuclides, id)?.z;
            min_z = min_z.min(i64::try_from(z).unwrap_or(i64::MAX));
        }
        r.category[i] =
            category_of(chapter, &r.reaction_handle[i], max_lhs_z, min_z);

        // `reaclib_input.f90:600-613`: one dict entry per reaction, and a
        // reverse entry when the reverse handle is not blank.
        let iv = i64::try_from(i + 1).unwrap_or(i64::MAX);
        r.reaction_dict
            .get_or_insert_with(IntegerDict::new)
            .define(&r.reaction_handle[i], iv);
        if !r.reverse_handle[i].trim_end_matches(' ').is_empty() {
            r.reverse_dict
                .get_or_insert_with(IntegerDict::new)
                .define(&r.reverse_handle[i], iv);
        }
    }

    // `integer_dict_create_hash` of both dicts; an unassociated dict (no
    // reaction, or no reverse handle) is `ierr = -1` and `mesa_error`
    // (`reaclib_input.f90:616-628`).
    for (d, what) in [
        (&mut r.reaction_dict, "reaction_dict"),
        (&mut r.reverse_dict, "reverse_dict"),
    ] {
        let ok = d.as_mut().is_some_and(|d| d.create_hash().is_ok());
        if !ok {
            return Err(ReaclibInputError::Handle(format!(
                "FATAL ERROR: extract_rates_from_reaclib failed in \
                 integer_dict_create_hash ({what})"
            )));
        }
    }

    // don't allow blanks in reaction flag
    for f in &mut r.reaction_flag {
        if *f == ' ' {
            *f = '-';
        }
    }
    Ok(r)
}

/// Result of [`do_extract_rates`]: the table and the fields upstream fills in
/// after it.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedRates {
    /// `extract_rates_from_reaclib` output.
    pub data: ReactionData,
    /// `set_up_network_information` output.
    pub network: NetworkInformation,
    /// `weight(1:nreactions)`.
    pub weight: Vec<f64>,
    /// `weight_reverse(1:nreactions)`.
    pub weight_reverse: Vec<f64>,
    /// `compute_rev_ratio` output.
    pub rev: RevRatio,
}

/// `weak_mask`, `inverse_coefficients`, `inverse_exp` and `inverse_part`
/// written by `compute_rev_ratio` (`reaclib_support.f90:172-262`); entry
/// `i - 1` is reaction `i`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RevRatio {
    /// `weak_mask(i)`.
    pub weak_mask: Vec<f64>,
    /// `inverse_coefficients(1:2, i)`.
    pub inverse_coefficients: Vec<[f64; 2]>,
    /// `inverse_exp(i)`.
    pub inverse_exp: Vec<i32>,
    /// `inverse_part(1:npart, i)`.
    pub inverse_part: Vec<[f64; NPART]>,
}

/// `npart` (`chem/public/chem_def.f90:66`).
pub const NPART: usize = 24;

/// `compute_rev_ratio` (`rates/private/reaclib_support.f90:172-262`) for the
/// extracted table `rates` and the nuclide data `winvn` (`chem_isos`).
///
/// # Errors
/// [`ReaclibInputError::UnknownNuclide`] for `prot` or `neut` missing from
/// `winvn` (upstream then indexes `W(-1)`, outside the array) or a species
/// id outside the catalog.
pub fn compute_rev_ratio(
    rates: &ReactionData,
    winvn: &NuclideCatalog,
) -> Result<RevRatio, ReaclibInputError> {
    use spyres_const::{AVO, BOLTZM, HBAR, MEV_TO_ERGS, PI};
    // `mp`, `mn` are read and never used (`:186-188`); the lookups still
    // index `W` by `chem_get_iso_id`.
    for nm in ["prot", "neut"] {
        if winvn.get_nuclide_index(nm).is_none() {
            return Err(ReaclibInputError::UnknownNuclide(-1));
        }
    }
    let fac = spyres_math::pow_strict(
        1e9 * BOLTZM / (2.0 * PI * HBAR * HBAR * AVO),
        1.5,
    ) / AVO;
    let conv = MEV_TO_ERGS;
    let kb = BOLTZM;
    let n = rates.len();
    let mut out = RevRatio {
        weak_mask: vec![1.0; n],
        inverse_coefficients: vec![[0.0; 2]; n],
        inverse_exp: vec![0; n],
        inverse_part: vec![[0.0; NPART]; n],
    };
    for i in 0..n {
        let flag = rates.reaction_flag[i];
        if flag == 'w' || flag == 'e' {
            out.weak_mask[i] = 0.0;
            out.inverse_coefficients[i] = [-f64::MAX, 0.0];
            out.inverse_exp[i] = 0;
            out.inverse_part[i] = [1.0; NPART];
            continue;
        }
        let cidx = usize::try_from(rates.chapter[i] - 1)
            .ok()
            .filter(|&c| c < NIN.len())
            .ok_or(ReaclibInputError::BadChapter {
                record: i + 1,
                chapter: rates.chapter[i],
            })?;
        let ni = NIN[cidx];
        let no = NOUT[cidx];
        let nt = ni + no;
        let mut ent = Vec::with_capacity(nt);
        for &id in &rates.pspecies[i][..nt] {
            ent.push(entry(winvn, id)?);
        }
        // g(1:Nt) = 2*spin + 1; mass(1:Nt) = W
        let g: Vec<f64> = ent.iter().map(|e| 2.0 * e.spin + 1.0).collect();
        let mass: Vec<f64> = ent.iter().map(|e| e.w).collect();
        let prod = |v: &[f64]| v.iter().fold(1.0_f64, |a, &b| a * b);
        let tmp = prod(&mass[..ni]) / prod(&mass[ni..]);
        let mut c1 = spyres_math::pow_strict(tmp, 1.5)
            * (prod(&g[..ni]) / prod(&g[ni..]));
        let sum = |v: &[&NuclideEntry]| {
            v.iter().fold(0.0_f64, |a, e| a + e.binding_energy)
        };
        let sum1 = sum(&ent[..ni]);
        let sum2 = sum(&ent[ni..]);
        let c2 = (sum1 - sum2) * conv / kb / 1e9;
        let ie =
            i32::try_from(ni).unwrap_or(0) - i32::try_from(no).unwrap_or(0);
        let mut inv_exp = ie;
        if ie != 0 {
            c1 *= spyres_math::powi_strict(fac, ie);
        } else {
            inv_exp = 0;
        }
        out.inverse_coefficients[i] = [spyres_math::log_strict(c1), c2];
        out.inverse_exp[i] = inv_exp;
        let mut part = [0.0; NPART];
        for (k, slot) in part.iter_mut().enumerate() {
            let pin = ent[..ni].iter().fold(1.0_f64, |a, e| a * e.pfcn[k]);
            let pout = ent[ni..].iter().fold(1.0_f64, |a, e| a * e.pfcn[k]);
            *slot = pin / pout;
        }
        out.inverse_part[i] = part;
    }
    Ok(out)
}

/// `do_extract_rates` (`reaclib_input.f90:32-69`), also reached through
/// `extract_reaclib_rates` (`rates_lib.f90:214-224`) and
/// `finish_rates_def_init` (`rates_initialize.f90:29-62`):
/// `extract_rates_from_reaclib`, `set_up_network_information`,
/// `assign_weights`, `compute_rev_ratio`.
///
/// # Errors
/// As [`extract_rates_from_reaclib`] and [`compute_rev_ratio`], and an
/// error from `set_up_network_information` for an empty table.
pub fn do_extract_rates<W, I>(
    reaclib: &ReaclibData,
    nuclides: &NuclideCatalog,
    set: &[NuclideSetEntry],
    use_weaklib: bool,
    weak_rate_id: W,
    weak_info: I,
) -> Result<ExtractedRates, ReaclibInputError>
where
    W: Fn(&str, &str) -> usize,
    I: Fn(&str, &str) -> Option<WeakInfoEntry>,
{
    do_extract_rates_with(
        reaclib,
        nuclides,
        set,
        use_weaklib,
        weak_rate_id,
        weak_info,
    )
}

/// [`do_extract_rates`] (the body shared with [`crate::rates_state`]).
///
/// # Errors
/// As [`do_extract_rates`].
pub fn do_extract_rates_with<W, I>(
    reaclib: &ReaclibData,
    nuclides: &NuclideCatalog,
    set: &[NuclideSetEntry],
    use_weaklib: bool,
    weak_rate_id: W,
    weak_info: I,
) -> Result<ExtractedRates, ReaclibInputError>
where
    W: Fn(&str, &str) -> usize,
    I: Fn(&str, &str) -> Option<WeakInfoEntry>,
{
    let data = extract_rates_from_reaclib(
        reaclib,
        nuclides,
        set,
        use_weaklib,
        weak_rate_id,
        weak_info,
    )?;
    let network = set_up_network_information(&data.chapter)
        .map_err(|e| ReaclibInputError::Handle(e.to_string()))?;
    let (weight, weight_reverse) =
        assign_weights(&data.chapter, &data.pspecies);
    let rev = compute_rev_ratio(&data, nuclides)?;
    Ok(ExtractedRates {
        data,
        network,
        weight,
        weight_reverse,
        rev,
    })
}
