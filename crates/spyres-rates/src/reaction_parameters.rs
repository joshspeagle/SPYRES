// SPDX-License-Identifier: GPL-3.0-or-later
//! Fixed-format `reactions.list` parser of MESA `rates`
//! (`rates/private/rates_initialize.f90`, `read_reaction_parameters` and its
//! internal routines, `#1301`).
//!
//! Upstream fills module arrays (`reaction_inputs`, `std_reaction_Qs`, ...)
//! in place. Here [`read_reaction_parameters`] takes the upstream module
//! state it reads (the predefined reaction names, the nuclide catalog and the
//! `weak_info.list` lookup) as arguments and returns the arrays it writes in
//! [`ReactionParameters`]. All indices stored in the arrays are 1-based
//! `chem_id` or reaction ids exactly as upstream stores them; the vectors
//! themselves are 0-based (`ir - 1`).
//!
//! `read_reaction_parameters` leaves `reaction_is_reverse`,
//! `reaction_reaclib_lo/hi` and `reverse_reaction_id` at their
//! `alloc_and_init_reaction_parameters` values (`rates_initialize.f90:1194-1199`),
//! so they are not carried here.

use std::collections::HashMap;
use std::fmt;

use spyres_chem::{category_id, NuclideCatalog};
use spyres_const::LN2;
use spyres_math::str_to_double;

use crate::rates_api::{MAX_NUM_REACTION_INPUTS, MAX_NUM_REACTION_OUTPUTS};

/// `maxlen_reaction_Info` (`rates/public/rates_def.f90:124`).
pub const MAXLEN_REACTION_INFO: usize = 72;

/// Length of the Fortran `character (len=256) :: line` buffer
/// (`rates_initialize.f90:672`).
const LINE_LEN: usize = 256;

/// Error of the `reactions.list` parser.
///
/// Every variant is a path where upstream calls `mesa_error` (it stops the
/// run), returns a nonzero `ierr`, or reads memory it never set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReactionParametersError {
    /// `bad input iso` / `bad output iso` / `bad iso name for screening` /
    /// `bad category name` and the other messages upstream prints before
    /// `mesa_error` (`rates_initialize.f90:863-868, 892-897, 1005-1009,
    /// 1027-1031, 1047-1052`).
    BadField {
        /// Which field upstream complains about.
        what: &'static str,
        /// The text of the field.
        field: String,
        /// The whole input line.
        line: String,
    },
    /// `ye` or `rho` exponent too large for `rates_support`
    /// (`rates_initialize.f90:929-933, 940-945`).
    ExponentTooLarge {
        /// `"ye"` or `"rho"`.
        which: &'static str,
        /// The input line.
        line: String,
    },
    /// `check_std_reaction_Qs`, `check_std_reaction_neuQs`,
    /// `check_reaction_categories` or `check_reaction_info` found
    /// `count > 0` missing entries (`rates_initialize.f90:1086-1128`).
    MissingEntries {
        /// Which check failed.
        check: &'static str,
        /// Number of reactions flagged.
        count: usize,
    },
    /// A field slice `line(i:j)` runs past the 256-character buffer; upstream
    /// then reads past the end of `line`. The line never reaches that column
    /// in `reactions.list` (`rates_initialize.f90:1021-1050`; deferred issue
    /// #1443).
    FieldOutOfBounds {
        /// First column (1-based).
        i: usize,
        /// Last column (1-based).
        j: usize,
    },
    /// A list-directed integer read that upstream leaves unset: the field
    /// starts with `,` or `/` (null value), so `read_int` returns whatever
    /// the function result held (`rates_initialize.f90:1044-1050`; deferred
    /// issue #1443).
    UnsetIntegerRead {
        /// The text of the field.
        field: String,
    },
    /// A reaction name is predefined but `reaction_Name(ir)` was not
    /// provided in `predefined_names`.
    ///
    /// Not an upstream path; reported for a malformed argument only.
    InvalidArgument(&'static str),
    /// The chemical catalog has no nuclide with this `chem_id` (from
    /// `reaction_Qtotal`).
    Chem(String),
}

impl fmt::Display for ReactionParametersError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadField { what, field, line } => {
                write!(
                    f,
                    "bad {what} in reaction_parameters file <{field}>: {line}"
                )
            }
            Self::ExponentTooLarge { which, line } => write!(
                f,
                "must revise rates_support for large {which} exponent: {line}"
            ),
            Self::MissingEntries { check, count } => {
                write!(f, "{check}: {count} reactions missing entries")
            }
            Self::FieldOutOfBounds { i, j } => {
                write!(
                    f,
                    "line({i}:{j}) is beyond the {LINE_LEN}-character line"
                )
            }
            Self::UnsetIntegerRead { field } => {
                write!(f, "list-directed integer read of <{field}> leaves the result unset")
            }
            Self::InvalidArgument(msg) => write!(f, "{msg}"),
            Self::Chem(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for ReactionParametersError {}

/// Arrays written by `read_reaction_parameters` (module variables of
/// `rates_def`, one entry per reaction; entry `ir - 1` is reaction `ir`).
#[derive(Debug, Clone, PartialEq)]
pub struct ReactionParameters {
    /// `reaction_Name(ir)`.
    pub reaction_name: Vec<String>,
    /// `reaction_Info(ir)` (at most [`MAXLEN_REACTION_INFO`] characters).
    pub reaction_info: Vec<String>,
    /// `reaction_categories(ir)` (`-1` until read).
    pub reaction_categories: Vec<i32>,
    /// `reaction_screening_info(1:3, ir)`; `-1` where the field is blank
    /// (`chem_get_iso_id` returns `nuclide_not_found`).
    pub reaction_screening_info: Vec<[i32; 3]>,
    /// `weak_reaction_info(1:2, ir)`.
    pub weak_reaction_info: Vec<[i32; 2]>,
    /// `reaction_ye_rho_exponents(1:2, ir)`.
    pub reaction_ye_rho_exponents: Vec<[i32; 2]>,
    /// `reaction_inputs(1:2*max_num_reaction_inputs, ir)`: pairs
    /// `(count, chem_id)`.
    pub reaction_inputs: Vec<[i32; 2 * MAX_NUM_REACTION_INPUTS]>,
    /// `reaction_outputs(1:2*max_num_reaction_outputs, ir)`.
    pub reaction_outputs: Vec<[i32; 2 * MAX_NUM_REACTION_OUTPUTS]>,
    /// `std_reaction_Qs(ir)` (MeV; `-1d99` until read).
    pub std_reaction_qs: Vec<f64>,
    /// `std_reaction_neuQs(ir)` (MeV; `-1d99` until read).
    pub std_reaction_neu_qs: Vec<f64>,
    /// `weak_lowT_rate(ir)` (s^-1; `-1d99` until set).
    pub weak_low_t_rate: Vec<f64>,
}

impl ReactionParameters {
    /// `alloc_and_init_reaction_parameters` followed by the `reaction_Name`
    /// array of `init1_rates_info` (`rates_initialize.f90:1171-1207, 1270-1285`).
    fn new(predefined_names: &[String]) -> Self {
        let n = predefined_names.len();
        Self {
            reaction_name: predefined_names.to_vec(),
            reaction_info: vec![String::new(); n],
            reaction_categories: vec![-1; n],
            reaction_screening_info: vec![[0; 3]; n],
            weak_reaction_info: vec![[0; 2]; n],
            reaction_ye_rho_exponents: vec![[0; 2]; n],
            reaction_inputs: vec![[0; 2 * MAX_NUM_REACTION_INPUTS]; n],
            reaction_outputs: vec![[0; 2 * MAX_NUM_REACTION_OUTPUTS]; n],
            std_reaction_qs: vec![-1e99; n],
            std_reaction_neu_qs: vec![-1e99; n],
            weak_low_t_rate: vec![-1e99; n],
        }
    }

    /// `increase_num_reactions` plus the defaults `grow_reactions_arrays`
    /// writes into the new entry (`rates_initialize.f90:1133-1168,
    /// 1305-1366`). The new `reaction_Name` entry is left empty: upstream
    /// copies the old names into a fresh array and never sets the new one
    /// on the `r ` path.
    fn increase_num_reactions(&mut self) {
        self.reaction_name.push(String::new());
        self.reaction_info.push(String::new());
        self.reaction_categories.push(-1);
        self.reaction_screening_info.push([0; 3]);
        self.weak_reaction_info.push([0; 2]);
        self.reaction_ye_rho_exponents.push([0; 2]);
        self.reaction_inputs.push([0; 2 * MAX_NUM_REACTION_INPUTS]);
        self.reaction_outputs
            .push([0; 2 * MAX_NUM_REACTION_OUTPUTS]);
        self.std_reaction_qs.push(-1e99);
        self.std_reaction_neu_qs.push(-1e99);
        self.weak_low_t_rate.push(-1e99);
    }

    /// `rates_reaction_id_max`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.reaction_name.len()
    }

    /// Whether no reaction is defined.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.reaction_name.is_empty()
    }

    /// `get_Qtotal(ir)` (`rates_initialize.f90:1210-1243`), `ir` 1-based.
    ///
    /// # Errors
    /// Returns [`ReactionParametersError::Chem`] if `reaction_Qtotal` fails
    /// on an unknown `chem_id`.
    pub fn get_qtotal(
        &self,
        ir: usize,
        nuclides: &NuclideCatalog,
    ) -> Result<f64, ReactionParametersError> {
        let mut reactants: Vec<usize> = Vec::new();
        let inp = &self.reaction_inputs[ir - 1];
        for k in (0..2 * MAX_NUM_REACTION_INPUTS).step_by(2) {
            let n = inp[k];
            if n == 0 {
                break;
            }
            let ii = chem_id(inp[k + 1])?;
            for _ in 0..n {
                reactants.push(ii);
            }
        }
        let num_in = reactants.len();
        let outp = &self.reaction_outputs[ir - 1];
        for k in (0..2 * MAX_NUM_REACTION_OUTPUTS).step_by(2) {
            let n = outp[k];
            if n == 0 {
                break;
            }
            let ii = chem_id(outp[k + 1])?;
            for _ in 0..n {
                reactants.push(ii);
            }
        }
        let num_out = reactants.len() - num_in;
        nuclides
            .reaction_qtotal(num_in, num_out, &reactants)
            .map_err(|e| ReactionParametersError::Chem(e.to_string()))
    }
}

fn chem_id(id: i32) -> Result<usize, ReactionParametersError> {
    usize::try_from(id).map_err(|_| {
        ReactionParametersError::Chem(format!("negative chem_id {id}"))
    })
}

/// A `weak_info.list` entry as `read_reaction_parameters` uses it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeakInfoEntry {
    /// `weak_info_list_halflife(j)` (s).
    pub halflife: f64,
    /// `weak_info_list_Qneu(j)` (MeV).
    pub qneu: f64,
}

/// One line of `reactions.list` held as the 256-character Fortran buffer.
struct Line {
    buf: [u8; LINE_LEN],
    /// `len_trim(line)`.
    len: usize,
}

impl Line {
    fn new(record: &str) -> Self {
        let mut buf = [b' '; LINE_LEN];
        let bytes = record.as_bytes();
        let n = bytes.len().min(LINE_LEN);
        buf[..n].copy_from_slice(&bytes[..n]);
        let len = buf.iter().rposition(|&c| c != b' ').map_or(0, |p| p + 1);
        Self { buf, len }
    }

    /// `line(i:j)` with 1-based inclusive columns.
    fn field(
        &self,
        i: usize,
        j: usize,
    ) -> Result<String, ReactionParametersError> {
        if i == 0 || j > LINE_LEN || i > j + 1 {
            return Err(ReactionParametersError::FieldOutOfBounds { i, j });
        }
        Ok(String::from_utf8_lossy(&self.buf[i - 1..j]).into_owned())
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.buf[..self.len]).into_owned()
    }
}

/// `chem_get_iso_id(line(i:j))` (`read_iso`, `rates_initialize.f90:1044-1049`):
/// `chem_id`, or `-1` (`nuclide_not_found`) when the name is absent.
fn read_iso(
    line: &Line,
    nuclides: &NuclideCatalog,
    i: usize,
    j: usize,
) -> Result<i32, ReactionParametersError> {
    let s = line.field(i, j)?;
    // `chem_get_iso_id` gets a 64-character copy of the field
    // (`character (len=64) :: str; str = line(i:j)`).
    let s: String = s.chars().take(64).collect();
    Ok(nuclides
        .get_nuclide_index(&s)
        .map_or(-1, |v| i32::try_from(v).unwrap_or(-1)))
}

/// `read(str,fmt=*,iostat=ierr) read_int; if (ierr /= 0) read_int = 0`
/// (`rates_initialize.f90:1051-1058`) on `line(i:j)`.
fn read_int(
    line: &Line,
    i: usize,
    j: usize,
) -> Result<i32, ReactionParametersError> {
    let s = line.field(i, j)?;
    let t = s.trim_start_matches(' ');
    // A blank record is end-of-file for a list-directed read: `iostat /= 0`.
    let Some(first) = t.chars().next() else {
        return Ok(0);
    };
    if first == ',' || first == '/' {
        return Err(ReactionParametersError::UnsetIntegerRead { field: s });
    }
    let token: &str = t.split([' ', ',', '/']).next().unwrap_or("");
    Ok(token.parse::<i32>().unwrap_or(0))
}

/// `read_dbl` (`rates_initialize.f90:1060-1073`): `0` when blank or
/// unparsable.
fn read_dbl(
    line: &Line,
    i: usize,
    j: usize,
) -> Result<f64, ReactionParametersError> {
    let s = line.field(i, j)?;
    if s.trim_end_matches(' ').is_empty() {
        return Ok(0.0);
    }
    Ok(str_to_double(&s).unwrap_or(0.0))
}

fn bad(
    what: &'static str,
    line: &Line,
    i: usize,
    j: usize,
) -> ReactionParametersError {
    ReactionParametersError::BadField {
        what,
        field: line.field(i, j).unwrap_or_default(),
        line: line.text(),
    }
}

/// Parse `reactions.list` text (`read_reaction_parameters`,
/// `rates/private/rates_initialize.f90:665-1131`).
///
/// * `text`: the file content, one record per line.
/// * `predefined_names`: `reaction_Name(1:num_predefined_reactions)` as set by
///   `set_reaction_names` (`rates_initialize.f90:1270-1285`); upstream seeds
///   `reaction_names_dict` with them (`rates_def.f90:903-910`).
/// * `nuclides`: the `chem_isos` catalog.
/// * `weak_info`: `do_get_weak_info_list_id(name1, name2)` followed by
///   reading `weak_info_list_halflife(j)` and `weak_info_list_Qneu(j)`;
///   `None` when `j == 0`.
///
/// `set_weak_lowT_rate` (`rates_initialize.f90:403-459`) runs here before
/// `finish_rates_def_init` fills `reaclib_rates` (`rates_initialize.f90:1256,
/// 1262`), so `do_reaclib_indices_for_reaction` finds no reaction
/// (`reaclib_eval.f90:249-253`) and only the `weak_info.list` half-life
/// branch (`rates_initialize.f90:424-437`) is reached.
///
/// # Errors
/// Returns the [`ReactionParametersError`] for every path where upstream
/// stops or reads unset memory.
#[allow(clippy::too_many_lines, clippy::cast_sign_loss)]
pub fn read_reaction_parameters<F>(
    text: &str,
    predefined_names: &[String],
    nuclides: &NuclideCatalog,
    weak_info: F,
) -> Result<ReactionParameters, ReactionParametersError>
where
    F: Fn(&str, &str) -> Option<WeakInfoEntry>,
{
    let mut st = ReactionParameters::new(predefined_names);
    // `reaction_names_dict` (`rates_def.f90:903-910`); a Fortran string
    // compare ignores trailing blanks.
    let mut names_dict: HashMap<String, usize> = HashMap::new();
    for (idx, name) in predefined_names.iter().enumerate() {
        names_dict.insert(name.trim_end_matches(' ').to_string(), idx + 1);
    }

    // `do cnt = 1, rates_reaction_id_max*10` (`rates_initialize.f90:704`);
    // the bound is fixed on entry to the loop.
    let max_lines = predefined_names.len() * 10;
    for record in text.split_terminator('\n').take(max_lines) {
        let line = Line::new(record);
        if line.len == 0 {
            continue;
        }
        if line.buf[0] == b'!' {
            continue;
        }

        let rname_full = line.field(1, 35)?;
        let rname = rname_full.trim_end_matches(' ').to_string();

        let ir: usize;
        if &line.buf[0..2] == b"r " {
            st.increase_num_reactions();
            ir = st.len();
        } else {
            let found = names_dict.get(&rname).copied().unwrap_or(0);
            if found == 0 {
                st.increase_num_reactions();
                ir = st.len();
                st.reaction_name[ir - 1].clone_from(&rname);
                names_dict.insert(rname.clone(), ir);
            } else {
                ir = found;
            }
        }
        let x = ir - 1;

        // read_inputs (`rates_initialize.f90:845-870`)
        let mut i = 36usize;
        for k in (0..2 * MAX_NUM_REACTION_INPUTS).step_by(2) {
            let j = i + 2;
            let n = read_int(&line, i, j)?;
            if n == 0 {
                break;
            }
            st.reaction_inputs[x][k] = n;
            i = j + 1;
            let j = i + 7;
            let ii = read_iso(&line, nuclides, i, j)?;
            if ii <= 0 {
                return Err(bad("input iso", &line, i, j));
            }
            i = j + 2;
            st.reaction_inputs[x][k + 1] = ii;
        }

        // read_outputs (`rates_initialize.f90:874-904`)
        let mut i = 74usize;
        for k in (0..2 * MAX_NUM_REACTION_OUTPUTS).step_by(2) {
            let j = i + 2;
            let n = read_int(&line, i, j)?;
            if n == 0 {
                break;
            }
            st.reaction_outputs[x][k] = n;
            i = j + 1;
            let j = i + 7;
            let ii = read_iso(&line, nuclides, i, j)?;
            if ii <= 0 {
                return Err(bad("output iso", &line, i, j));
            }
            i = j + 2;
            st.reaction_outputs[x][k + 1] = ii;
        }

        // read_Q (`rates_initialize.f90:908-915`); `missing_dbl` tests
        // `len_trim(str) == 0` of `line(110:127)`.
        let q_field = line.field(110, 127)?;
        if q_field.trim_end_matches(' ').is_empty() {
            st.std_reaction_qs[x] = st.get_qtotal(ir, nuclides)?;
        } else {
            st.std_reaction_qs[x] = read_dbl(&line, 110, 127)?;
        }

        // read_Qneu (`rates_initialize.f90:918-922`)
        st.std_reaction_neu_qs[x] = read_dbl(&line, 128, 143)?;

        // read_ye_rho_exponent1 (`rates_initialize.f90:925-933`)
        let ye = read_int(&line, 144, 149)?;
        st.reaction_ye_rho_exponents[x][0] = ye;
        if ye > 2 {
            return Err(ReactionParametersError::ExponentTooLarge {
                which: "ye",
                line: line.text(),
            });
        }

        // read_ye_rho_exponent2 (`rates_initialize.f90:936-946`)
        let mut ii = read_int(&line, 150, 155)?;
        if ii > 0 {
            ii -= 1;
        }
        st.reaction_ye_rho_exponents[x][1] = ii;
        if ii > 4 {
            return Err(ReactionParametersError::ExponentTooLarge {
                which: "rho",
                line: line.text(),
            });
        }

        // read_screening_info(1..3) (`rates_initialize.f90:949-974`)
        for (which, (i, j)) in
            [(156, 160), (162, 166), (168, 172)].into_iter().enumerate()
        {
            let ii = read_iso(&line, nuclides, i, j)?;
            st.reaction_screening_info[x][which] = ii;
            let empty = line.field(i, j)?.bytes().all(|c| c == b' ');
            if ii <= 0 && !empty {
                return Err(bad("iso name for screening", &line, i, j));
            }
        }

        // read_weak_info(1..2) (`rates_initialize.f90:977-1011`)
        for (which, (i, j)) in [(174, 178), (180, 184)].into_iter().enumerate()
        {
            let ii = read_iso(&line, nuclides, i, j)?;
            st.weak_reaction_info[x][which] = ii;
            let empty = line.field(i, j)?.bytes().all(|c| c == b' ');
            if ii <= 0 && !empty {
                return Err(bad("iso name for weak", &line, i, j));
            }
            if ii > 0 {
                // "DO NOT USE reactions.list FOR WEAK ISOS; just give Qneu"
                return Err(bad("weak iso (give Qneu instead)", &line, i, j));
            }
        }

        if st.std_reaction_neu_qs[x] > 0.0 {
            st.weak_reaction_info[x][0] = st.reaction_inputs[x][1];
            st.weak_reaction_info[x][1] = st.reaction_outputs[x][1];
        }

        if st.std_reaction_neu_qs[x] == 0.0
            && st.weak_reaction_info[x][0] > 0
            && st.weak_reaction_info[x][1] > 0
        {
            let (n1, n2) = weak_names(&st, x, nuclides)?;
            if let Some(w) = weak_info(&n1, &n2) {
                st.std_reaction_neu_qs[x] = w.qneu;
            }
        }

        if st.std_reaction_neu_qs[x] > 0.0 {
            set_weak_low_t_rate(&mut st, x, nuclides, &weak_info)?;
        }

        // read_category_id (`rates_initialize.f90:1014-1026`)
        let cname = line.field(190, 203)?;
        let ic = category_id(&cname);
        if ic == 0 {
            return Err(bad("category name", &line, 190, 203));
        }
        st.reaction_categories[x] = i32::try_from(ic).unwrap_or(0);

        // read_reaction_Info (`rates_initialize.f90:1029-1041`)
        let i0 = 208usize;
        let avail = i64::try_from(line.len).unwrap_or(0)
            - i64::try_from(i0).unwrap_or(0)
            + 1;
        let ii = avail.min(i64::try_from(MAXLEN_REACTION_INFO).unwrap_or(0));
        let mut info = String::new();
        for (jj, col) in (1..=MAXLEN_REACTION_INFO).zip(i0..) {
            if i64::try_from(jj).unwrap_or(0) <= ii {
                info.push(char::from(line.buf[col - 1]));
            } else {
                info.push(' ');
            }
        }
        st.reaction_info[x] = info.trim_end_matches(' ').to_string();
    }

    // check_std_reaction_Qs ... check_reaction_info
    // (`rates_initialize.f90:1086-1128`).
    let n = st.len();
    let count = (0..n).filter(|&i| st.std_reaction_qs[i] < -1e50).count();
    if count > 0 {
        return Err(ReactionParametersError::MissingEntries {
            check: "check_std_reaction_Qs",
            count,
        });
    }
    let count = (0..n)
        .filter(|&i| st.std_reaction_neu_qs[i] < -1e50)
        .count();
    if count > 0 {
        return Err(ReactionParametersError::MissingEntries {
            check: "check_std_reaction_neuQs",
            count,
        });
    }
    let count = (0..n).filter(|&i| st.reaction_categories[i] < 0).count();
    if count > 0 {
        return Err(ReactionParametersError::MissingEntries {
            check: "check_reaction_categories",
            count,
        });
    }
    let count = (0..n).filter(|&i| st.reaction_info[i].is_empty()).count();
    if count > 0 {
        return Err(ReactionParametersError::MissingEntries {
            check: "check_reaction_info",
            count,
        });
    }
    Ok(st)
}

/// `chem_isos% name(weak_reaction_info(1:2, ir))`.
fn weak_names(
    st: &ReactionParameters,
    x: usize,
    nuclides: &NuclideCatalog,
) -> Result<(String, String), ReactionParametersError> {
    let name = |id: i32| -> Result<String, ReactionParametersError> {
        let id = chem_id(id)?;
        nuclides
            .get_by_id(id)
            .map(|e| e.name.clone())
            .ok_or_else(|| {
                ReactionParametersError::Chem(format!("unknown chem_id {id}"))
            })
    };
    Ok((
        name(st.weak_reaction_info[x][0])?,
        name(st.weak_reaction_info[x][1])?,
    ))
}

/// `set_weak_lowT_rate` for the state seen while `reactions.list` is read
/// (`rates_initialize.f90:403-459`): `reaclib_rates` is still empty, so the
/// "not in reaclib" branch (`:424-437`) is the only one reached.
fn set_weak_low_t_rate<F>(
    st: &mut ReactionParameters,
    x: usize,
    nuclides: &NuclideCatalog,
    weak_info: &F,
) -> Result<(), ReactionParametersError>
where
    F: Fn(&str, &str) -> Option<WeakInfoEntry>,
{
    if st.weak_reaction_info[x][0] == 0 || st.weak_reaction_info[x][1] == 0 {
        return Ok(());
    }
    let (n1, n2) = weak_names(st, x, nuclides)?;
    if let Some(w) = weak_info(&n1, &n2) {
        if w.halflife > 0.0 {
            st.weak_low_t_rate[x] = LN2 / w.halflife;
            return Ok(());
        }
    }
    st.weak_low_t_rate[x] = -1e-99;
    Ok(())
}
