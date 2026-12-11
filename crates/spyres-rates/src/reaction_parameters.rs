// SPDX-License-Identifier: GPL-3.0-or-later
//! Fixed-format `reactions.list` parser of MESA `rates`
//! (`rates/private/rates_initialize.f90`, `read_reaction_parameters` and its
//! internal routines, `#1301`).
//!
//! Upstream fills module arrays (`reaction_inputs`, `std_reaction_Qs`, ...)
//! in place; so does `read_reaction_parameters_into`, on a
//! [`RatesState`] (entry point `RatesState::read_reaction_parameters`). All
//! indices stored in the arrays are 1-based `chem_id` or reaction ids exactly
//! as upstream stores them; the vectors themselves are 0-based (`ir - 1`).
//!
//! `read_reaction_parameters` leaves `reaction_is_reverse`,
//! `reaction_reaclib_lo/hi` and `reverse_reaction_id` at their
//! `alloc_and_init_reaction_parameters` values (`rates_initialize.f90:1194-1199`),
//! so they are not carried here.

use std::fmt;

use spyres_chem::{category_id, NuclideCatalog};
use spyres_utils::{IntegerDict, Records};

use crate::mesa_io::{str_to_double_list, ListReal};
use crate::rates_state::{fchar, RatesState, MAXLEN_REACTION_NAME};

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

/// `read_dbl` (`rates_initialize.f90:1053-1064`): `0` when blank
/// (`len_trim == 0`) or when `str_to_double` fails.
fn read_dbl(
    line: &Line,
    i: usize,
    j: usize,
) -> Result<f64, ReactionParametersError> {
    let s = line.field(i, j)?;
    if s.trim_end_matches(' ').is_empty() {
        return Ok(0.0);
    }
    match str_to_double_list(&s) {
        ListReal::Value(v) => Ok(v),
        ListReal::End | ListReal::Bad => Ok(0.0),
        ListReal::Null => {
            Err(ReactionParametersError::UnsetIntegerRead { field: s })
        }
    }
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

/// The line loop and checks of `read_reaction_parameters`
/// (`rates/private/rates_initialize.f90:699-843, 1073-1131`) on the text of
/// the open file, writing the `rates_def` arrays of `st` in place
/// (`alloc_and_init_reaction_parameters` has run).
///
/// # Errors
/// Returns the [`ReactionParametersError`] for every path where upstream
/// stops or reads unset memory.
#[allow(clippy::too_many_lines, clippy::cast_sign_loss)]
pub(crate) fn read_reaction_parameters_into(
    st: &mut RatesState,
    text: &str,
    nuclides: &NuclideCatalog,
) -> Result<(), ReactionParametersError> {
    // `do cnt = 1, rates_reaction_id_max*10` (`rates_initialize.f90:699`);
    // the bound is fixed on entry to the loop.
    let max_lines = st.rates_reaction_id_max * 10;
    for record in Records::new(text).take(max_lines) {
        let line = Line::new(record);
        if line.len == 0 {
            continue;
        }
        if line.buf[0] == b'!' {
            continue;
        }

        let rname_full = line.field(1, 35)?;
        let rname = rname_full.trim_end_matches(' ').to_string();

        let ir = if &line.buf[0..2] == b"r " {
            st.increase_num_reactions();
            st.rates_reaction_id_max
        } else {
            st.get_rates_reaction_id(&rname)
        };
        let ir = if ir == 0 {
            st.increase_num_reactions();
            let ir = st.rates_reaction_id_max;
            // `reaction_Name(ir) = rname` (`character(len=32)`).
            let name = fchar(&rname, MAXLEN_REACTION_NAME);
            st.reaction_name[ir - 1] = Some(name.clone());
            st.reaction_names_dict
                .get_or_insert_with(IntegerDict::new)
                .define(&name, i64::try_from(ir).unwrap_or(i64::MAX));
            ir
        } else {
            ir
        };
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
            st.std_reaction_qs[x] = st
                .get_qtotal(ir, nuclides)
                .map_err(|e| ReactionParametersError::Chem(e.to_string()))?;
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
            let (n1, n2) = weak_names(st, x, nuclides)?;
            let j = st.do_get_weak_info_list_id(&n1, &n2);
            if j > 0 {
                st.std_reaction_neu_qs[x] = st.weak_info_list_qneu[j - 1];
            }
        }

        if st.std_reaction_neu_qs[x] > 0.0 {
            st.set_weak_low_t_rate(ir, nuclides)
                .map_err(|e| ReactionParametersError::Chem(e.to_string()))?;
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
    let n = st.rates_reaction_id_max;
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
    Ok(())
}

/// `chem_isos% name(weak_reaction_info(1:2, ir))`.
fn weak_names(
    st: &RatesState,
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
