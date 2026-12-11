// SPDX-License-Identifier: GPL-3.0-or-later
//! Public-API and bookkeeping routines of MESA `rates` that carry no table
//! data: `rates/public/rates_def.f90`, `rates/public/rates_lib.f90` and
//! `rates/private/reaclib_support.f90` (`#1301`).
//!
//! Upstream stores these through module variables (`rattab_*`,
//! `reaction_inputs`, `chem_isos`, ...). Here every routine takes the
//! upstream inputs as arguments and returns what upstream writes, so the
//! arithmetic and branch order are upstream's own.

use spyres_utils::{tokenize, Token};

use crate::loader::RatesCatalog;
use crate::ratelib_unwired::jina::get1_reaction_handle;
use crate::ratelib_unwired::weak_and_utils::{
    mazurek, mazurek_init, n14_electron_capture_rate,
};
use crate::raw_rates::get_reaclib_rate_and_dlnt;
use crate::types::{RatesError, DEFAULT_REACLIB_MIN_T9};
use spyres_math::{f_div_mesa, f_mul_mesa};

// ---------------------------------------------------------------------------
// rates_def.f90
// ---------------------------------------------------------------------------

/// `max_num_reaction_inputs` (`rates_def.f90:155`).
pub const MAX_NUM_REACTION_INPUTS: usize = 3;
/// `max_num_reaction_outputs` (`rates_def.f90:162`).
pub const MAX_NUM_REACTION_OUTPUTS: usize = 4;
/// `rattab_points_per_decade` (`rates_def.f90:300`).
pub const RATTAB_POINTS_PER_DECADE: i32 = 2000;

/// `no_screening` (`rates_def.f90:708`).
pub const NO_SCREENING: i32 = 0;
/// `extended_screening` (`rates_def.f90:710`).
pub const EXTENDED_SCREENING: i32 = 2;
/// `salpeter_screening` (`rates_def.f90:714`).
pub const SALPETER_SCREENING: i32 = 3;
/// `chugunov_screening` (`rates_def.f90:717`).
pub const CHUGUNOV_SCREENING: i32 = 4;
/// `other_screening` (`rates_def.f90:720`).
pub const OTHER_SCREENING: i32 = 5;

/// Rate-table temperature range written by `set_rattab_range`
/// (`rates_def.f90:1151-1175`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RattabRange {
    /// `rattab_tlo` ($\log_{10} T$).
    pub tlo: f64,
    /// `rattab_thi` ($\log_{10} T$).
    pub thi: f64,
    /// `rattab_temp_lo` ($\mathrm{K}$).
    pub temp_lo: f64,
    /// `rattab_temp_hi` ($\mathrm{K}$).
    pub temp_hi: f64,
    /// `nrattab`.
    pub nrattab: i32,
    /// `rattab_tstp`.
    pub tstp: f64,
}

/// Set the rate-table temperature range (`set_rattab_range`,
/// `rates_def.f90:1151-1175`).
///
/// `tlo` and `thi` are $\log_{10} T$. The point count is the Fortran
/// real-to-integer assignment (truncation toward zero).
#[must_use]
pub fn set_rattab_range(tlo: f64, thi: f64) -> RattabRange {
    if (thi - tlo).abs() < 1e-6 {
        let temp_lo = spyres_math::exp10(tlo);
        return RattabRange {
            tlo,
            thi: tlo,
            temp_lo,
            temp_hi: temp_lo,
            nrattab: 1,
            tstp: 0.0,
        };
    }
    let temp_hi = spyres_math::exp10(thi);
    let temp_lo = spyres_math::exp10(tlo);
    // rates_def.f90:1167: `nrattab = points*(thi - tlo) + 1`.
    let nrattab =
        (f64::from(RATTAB_POINTS_PER_DECADE) * (thi - tlo) + 1.0) as i32;
    if nrattab <= 1 {
        RattabRange {
            tlo,
            thi: tlo,
            temp_lo,
            temp_hi,
            nrattab: 1,
            tstp: 0.0,
        }
    } else {
        RattabRange {
            tlo,
            thi,
            temp_lo,
            temp_hi,
            nrattab,
            tstp: (thi - tlo) / f64::from(nrattab - 1),
        }
    }
}

/// Values set by `do_start_rates_def_init` (`rates_def.f90:1137-1148`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RatesDefInit {
    /// Default rate-table range.
    pub rattab: RattabRange,
    /// `reaclib_min_T9`.
    pub reaclib_min_t9: f64,
}

/// `do_start_rates_def_init` (`rates_def.f90:1137-1148`).
#[must_use]
pub fn do_start_rates_def_init() -> RatesDefInit {
    RatesDefInit {
        rattab: set_rattab_range(5.30102999566398, 10.301029995664),
        reaclib_min_t9: DEFAULT_REACLIB_MIN_T9,
    }
}

/// Reaction names from `skip_warnings.list` (`create_skip_warnings_dict`,
/// `rates_def.f90:916-974`): every token must be a name token.
///
/// # Errors
/// [`RatesError::InvalidTableData`] where upstream sets `ierr = -1` for a
/// token that is not a name (`rates_def.f90:951-953`).
pub fn create_skip_warnings_dict(
    text: &str,
) -> Result<Vec<String>, RatesError> {
    let mut names = Vec::new();
    for tok in tokenize(text) {
        match tok {
            Token::Eof => break,
            Token::Name(s) => names.push(s),
            other => {
                return Err(RatesError::InvalidTableData(format!(
                    "skip_warnings.list: expected a name token, got \
                     {other:?} (rates_def.f90:951-953)"
                )));
            }
        }
    }
    Ok(names)
}

/// Number of reaction inputs (`get_num_reaction_inputs`,
/// `rates_def.f90:1243-1266`).
///
/// `column` is `reaction_inputs(:, ir)`, the interleaved (count, isotope)
/// pairs, so its length is `2*MAX_NUM_REACTION_INPUTS`.
#[must_use]
pub fn get_num_reaction_inputs(column: &[i32]) -> i32 {
    // `max_num_reaction_inputs == 3` is true upstream, so only the first
    // branch of the Fortran routine runs.
    if column[4] != 0 {
        3
    } else if column[2] != 0 {
        2
    } else {
        i32::from(column[0] != 0)
    }
}

/// Number of reaction outputs (`get_num_reaction_outputs`,
/// `rates_def.f90:1269-1292`).
///
/// `column` is `reaction_outputs(:, ir)`, of length
/// `2*MAX_NUM_REACTION_OUTPUTS`.
#[must_use]
pub fn get_num_reaction_outputs(column: &[i32]) -> i32 {
    // `max_num_reaction_outputs == 4`: the loop branch (:1278-1284).
    let mut n = MAX_NUM_REACTION_OUTPUTS as i32;
    let mut j = 1_usize;
    while j < 2 * MAX_NUM_REACTION_OUTPUTS {
        if column[j - 1] == 0 {
            n = ((j - 1) / 2) as i32;
            break;
        }
        j += 2;
    }
    n
}

// ---------------------------------------------------------------------------
// rates_lib.f90
// ---------------------------------------------------------------------------

/// Values `rates_warning_init` stores (`rates_lib.f90:99-108`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RatesWarningSettings {
    /// `warn_rates_for_high_temp`.
    pub warn_rates_for_high_temp: bool,
    /// `max_safe_logT_for_rates`.
    pub max_safe_log_t_for_rates: f64,
}

/// `rates_warning_init` (`rates_lib.f90:99-108`).
#[must_use]
pub const fn rates_warning_init(
    warn_rates_for_high_temp: bool,
    max_safe_log_t_for_rates: f64,
) -> RatesWarningSettings {
    RatesWarningSettings {
        warn_rates_for_high_temp,
        max_safe_log_t_for_rates,
    }
}

/// `eval_num_reaction_inputs` (`rates_lib.f90:301-305`).
#[must_use]
pub fn eval_num_reaction_inputs(column: &[i32]) -> i32 {
    get_num_reaction_inputs(column)
}

/// `eval_num_reaction_outputs` (`rates_lib.f90:307-311`).
#[must_use]
pub fn eval_num_reaction_outputs(column: &[i32]) -> i32 {
    get_num_reaction_outputs(column)
}

/// Coefficients `(a, b)` of the two-to-one reverse factor
/// `rev = a*T9^(3/2)*exp(b/T9)` (`rates_two_to_one_coeffs_for_reverse_factor`,
/// `rates_lib.f90:338-364`; Arnett, Supernovae and Nucleosynthesis,
/// eqn 3.136).
///
/// `q` is in MeV. `w` and `spin` are `chem_isos%W` and `chem_isos%spin`
/// indexed by isotope id.
///
/// # Errors
/// [`RatesError::InvalidOption`] for `q < 0` (upstream `ierr = -1`,
/// `rates_lib.f90:347-350`).
pub fn rates_two_to_one_coeffs_for_reverse_factor(
    q: f64,
    w: &[f64; 3],
    spin: &[f64; 3],
) -> Result<(f64, f64), RatesError> {
    if q < 0.0 {
        return Err(RatesError::InvalidOption(
            "two_to_one reverse factor requires Q >= 0 \
             (rates_lib.f90:347-350)"
                .to_string(),
        ));
    }
    let g_a = 2.0 * spin[0] + 1.0;
    let g_b = 2.0 * spin[1] + 1.0;
    let g_c = 2.0 * spin[2] + 1.0;
    let a = 9.8678e9
        * (g_a * g_b / g_c)
        * spyres_math::pow(w[0] * w[1] / w[2], 1.5);
    let b = -11.605 * q;
    Ok((a, b))
}

/// Two-to-one reverse factor and its temperature derivative
/// (`rates_two_to_one_reverse_factor`, `rates_lib.f90:366-380`).
///
/// # Errors
/// As [`rates_two_to_one_coeffs_for_reverse_factor`].
pub fn rates_two_to_one_reverse_factor(
    q: f64,
    t9: f64,
    t932: f64,
    w: &[f64; 3],
    spin: &[f64; 3],
) -> Result<(f64, f64), RatesError> {
    let (a, b) = rates_two_to_one_coeffs_for_reverse_factor(q, w, spin)?;
    let rev = a * t932 * spyres_math::exp(b / t9);
    let d_rev_dt = rev * (1.5 * t9 - b) / (t9 * t9 * 1e9);
    Ok((rev, d_rev_dt))
}

/// Coefficients `(a, b)` of the two-to-two reverse factor
/// `rev = a*exp(b/T9)` (`rates_two_to_two_coeffs_for_reverse_factor`,
/// `rates_lib.f90:382-410`; Arnett eqn 3.137).
///
/// Upstream sets `g_D = 2*spin(D) + 0.5` (`rates_lib.f90:404`), where the
/// other three statistical weights use `+ 1`; that value is reproduced
/// (deferred bug candidate).
///
/// # Errors
/// [`RatesError::InvalidOption`] for `q < 0` (`rates_lib.f90:395-398`).
pub fn rates_two_to_two_coeffs_for_reverse_factor(
    q: f64,
    w: &[f64; 4],
    spin: &[f64; 4],
) -> Result<(f64, f64), RatesError> {
    if q < 0.0 {
        return Err(RatesError::InvalidOption(
            "two_to_two reverse factor requires Q >= 0 \
             (rates_lib.f90:395-398)"
                .to_string(),
        ));
    }
    let g_a = 2.0 * spin[0] + 1.0;
    let g_b = 2.0 * spin[1] + 1.0;
    let g_c = 2.0 * spin[2] + 1.0;
    // Upstream uses `+ 0.5d0` for g_D (rates_lib.f90:402); deferred bug #1439.
    let g_d = 2.0 * spin[3] + 0.5;
    let a1 = spyres_math::f_mul_mesa(
        spyres_math::f_div_mesa(
            spyres_math::f_mul_mesa(g_a, g_b),
            spyres_math::f_mul_mesa(g_c, g_d),
        ),
        spyres_math::f_div_mesa(
            spyres_math::f_mul_mesa(w[0], w[1]),
            spyres_math::f_mul_mesa(w[2], w[3]),
        ),
    );
    let a = spyres_math::f_mul_mesa(a1, spyres_math::f_sqrt_mesa(a1));
    let b = -11.605 * q;
    Ok((a, b))
}

/// Two-to-two reverse factor and its temperature derivative
/// (`rates_two_to_two_reverse_factor`, `rates_lib.f90:412-427`).
///
/// # Errors
/// As [`rates_two_to_two_coeffs_for_reverse_factor`].
pub fn rates_two_to_two_reverse_factor(
    q: f64,
    t9: f64,
    w: &[f64; 4],
    spin: &[f64; 4],
) -> Result<(f64, f64), RatesError> {
    let (a, b) = rates_two_to_two_coeffs_for_reverse_factor(q, w, spin)?;
    let rev = a * spyres_math::exp(b / t9);
    let d_rev_dt = -rev * b / (t9 * t9 * 1e9);
    Ok((rev, d_rev_dt))
}

/// Screening option name for an integer code (`screening_option_str`,
/// `rates_lib.f90:648-671`).
///
/// # Errors
/// [`RatesError::InvalidOption`] for an unknown code (upstream `ierr = -1`
/// with an empty string, `rates_lib.f90:664-667`).
pub fn screening_option_str(
    which_screening_option: i32,
) -> Result<&'static str, RatesError> {
    match which_screening_option {
        OTHER_SCREENING => Ok("other_screening"),
        NO_SCREENING => Ok("no_screening"),
        EXTENDED_SCREENING => Ok("extended"),
        SALPETER_SCREENING => Ok("salpeter"),
        CHUGUNOV_SCREENING => Ok("chugunov"),
        other => Err(RatesError::InvalidOption(format!(
            "unknown screening option code {other} (rates_lib.f90:664-667)"
        ))),
    }
}

/// `eval_mazurek_rate` (`rates_lib.f90:869-874`): returns
/// `(rn56ec, sn56ec)`.
#[must_use]
pub fn eval_mazurek_rate(
    btemp: f64,
    bden: f64,
    y56: f64,
    ye: f64,
) -> (f64, f64) {
    mazurek(&mazurek_init(), btemp, bden, y56, ye)
}

/// `eval_n14_electron_capture_rate` (`rates_lib.f90:905-911`): the rate in
/// $\mathrm{s^{-1}}$.
#[must_use]
pub fn eval_n14_electron_capture_rate(temp: f64, rho: f64, ue: f64) -> f64 {
    n14_electron_capture_rate(temp, rho, ue)
}

// ---------------------------------------------------------------------------
// reaclib_support.f90
// ---------------------------------------------------------------------------

/// Reaction chapters (`rates_def.f90:57-67`).
pub mod chapter {
    /// `r_one_one`.
    pub const ONE_ONE: i32 = 1;
    /// `r_one_two`.
    pub const ONE_TWO: i32 = 2;
    /// `r_one_three`.
    pub const ONE_THREE: i32 = 3;
    /// `r_two_one`.
    pub const TWO_ONE: i32 = 4;
    /// `r_two_two`.
    pub const TWO_TWO: i32 = 5;
    /// `r_two_three`.
    pub const TWO_THREE: i32 = 6;
    /// `r_two_four`.
    pub const TWO_FOUR: i32 = 7;
    /// `r_three_one`.
    pub const THREE_ONE: i32 = 8;
    /// `r_three_two`.
    pub const THREE_TWO: i32 = 9;
    /// `r_four_two`.
    pub const FOUR_TWO: i32 = 10;
    /// `r_one_four`.
    pub const ONE_FOUR: i32 = 11;
}

/// `nchapters` (`rates_def.f90:43`).
pub const NCHAPTERS: usize = 11;

/// Chapter bookkeeping written by `set_up_network_information`
/// (`reaclib_support.f90:30-52`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NetworkInformation {
    /// `nchapters_included`.
    pub nchapters_included: usize,
    /// `chapters_present(1:nchapters)`.
    pub chapters_present: [i32; NCHAPTERS],
    /// `bookmarks(1:2, 1:nchapters)`, 1-based first and last reaction.
    pub bookmarks: [[i32; NCHAPTERS]; 2],
}

/// `set_up_network_information` (`reaclib_support.f90:30-52`) for the
/// per-reaction chapter list `chapter(1:nreactions)`.
///
/// Upstream indexes `bookmarks(2,current_chapter)` after the loop even for
/// `nreactions = 0` (`current_chapter = 0`, `reaclib_support.f90:51`); that
/// is outside the array and has no defined value (deferred issue #1440).
///
/// # Errors
/// [`RatesError::InvalidTableData`] for an empty list, or a chapter outside
/// `1..=nchapters` (both are out-of-bounds writes upstream).
pub fn set_up_network_information(
    chapter: &[i32],
) -> Result<NetworkInformation, RatesError> {
    let bad = |what: &str| {
        RatesError::InvalidTableData(format!(
            "set_up_network_information: {what} writes outside bookmarks \
             (reaclib_support.f90:38-51)"
        ))
    };
    let mut info = NetworkInformation {
        nchapters_included: 0,
        chapters_present: [0; NCHAPTERS],
        bookmarks: [[0; NCHAPTERS]; 2],
    };
    let mut current = 0_i32;
    for (k, &ch) in chapter.iter().enumerate() {
        let i = i32::try_from(k + 1).unwrap_or(i32::MAX);
        if ch != current {
            if current != 0 {
                info.bookmarks[1][(current - 1) as usize] = i - 1;
            }
            current = ch;
            if !(1..=NCHAPTERS as i32).contains(&current) {
                return Err(bad("chapter outside 1..=11"));
            }
            info.chapters_present[info.nchapters_included] = current;
            info.nchapters_included += 1;
            info.bookmarks[0][(current - 1) as usize] = i;
        }
    }
    if current == 0 {
        return Err(bad("nreactions = 0"));
    }
    info.bookmarks[1][(current - 1) as usize] =
        i32::try_from(chapter.len()).unwrap_or(i32::MAX);
    Ok(info)
}

/// `set_weight` of `assign_weights` (`reaclib_support.f90:148-168`): the
/// symmetry weight for the species ids `i1..i4`.
#[must_use]
pub fn set_weight(i1: i32, i2: i32, i3: i32, i4: i32) -> f64 {
    if i1 == i2 && i2 == i3 && i3 == i4 {
        1.0 / 24.0
    } else if i2 == i3 && (i1 == i2 || i3 == i4) {
        1.0 / 6.0
    } else if i1 == i2 {
        if i3 == i4 {
            1.0 / 4.0
        } else {
            1.0 / 2.0
        }
    } else if i2 == i3 || i3 == i4 {
        1.0 / 2.0
    } else {
        1.0
    }
}

/// Forward and reverse symmetry weights (`assign_weights`,
/// `reaclib_support.f90:55-169`).
///
/// `chapter[i]` and `pspecies[i]` (1-based species positions `1..=6` stored
/// at `0..6`) describe reaction `i`. Returns `(weight, weight_reverse)`.
///
/// A chapter outside `1..=11` matches no `select case` branch upstream, whose
/// `i1..i4` are reset to `-1..-4` on every iteration
/// (`reaclib_support.f90:63`, `:104`), so it gets weight 1 here as well.
#[must_use]
pub fn assign_weights(
    chapter: &[i32],
    pspecies: &[[i32; 6]],
) -> (Vec<f64>, Vec<f64>) {
    let n = chapter.len();
    let mut weight = Vec::with_capacity(n);
    let mut weight_reverse = Vec::with_capacity(n);
    for i in 0..n {
        let p = &pspecies[i];
        let (mut i1, mut i2, mut i3, mut i4) = (-1, -2, -3, -4);
        match chapter[i] {
            chapter::TWO_ONE
            | chapter::TWO_TWO
            | chapter::TWO_THREE
            | chapter::TWO_FOUR => {
                i1 = p[0];
                i2 = p[1];
            }
            chapter::THREE_ONE | chapter::THREE_TWO => {
                i1 = p[0];
                i2 = p[1];
                i3 = p[2];
            }
            chapter::FOUR_TWO => {
                i1 = p[0];
                i2 = p[1];
                i3 = p[2];
                i4 = p[3];
            }
            _ => {}
        }
        weight.push(set_weight(i1, i2, i3, i4));
    }
    for i in 0..n {
        let p = &pspecies[i];
        let (mut i1, mut i2, mut i3, mut i4) = (-1, -2, -3, -4);
        match chapter[i] {
            chapter::ONE_TWO => {
                i1 = p[1];
                i2 = p[2];
            }
            chapter::ONE_THREE => {
                i1 = p[1];
                i2 = p[2];
                i3 = p[3];
            }
            chapter::TWO_TWO => {
                i1 = p[2];
                i2 = p[3];
            }
            chapter::TWO_THREE => {
                i1 = p[2];
                i2 = p[3];
                i3 = p[4];
            }
            chapter::TWO_FOUR => {
                i1 = p[2];
                i2 = p[3];
                i3 = p[4];
                i4 = p[5];
            }
            chapter::THREE_TWO => {
                i1 = p[3];
                i2 = p[4];
            }
            chapter::FOUR_TWO => {
                i1 = p[4];
                i2 = p[5];
            }
            chapter::ONE_FOUR => {
                i1 = p[1];
                i2 = p[2];
                i3 = p[3];
                i4 = p[4];
            }
            _ => {}
        }
        weight_reverse.push(set_weight(i1, i2, i3, i4));
    }
    (weight, weight_reverse)
}

/// Reaction handle for isotope names, with `reaction_flag` (`reaction_handle`,
/// `reaclib_support.f90:371-379`).
///
/// Upstream takes isotope ids and reads `chem_isos`; the shared handle
/// builder here takes the isotope names.
///
/// # Errors
/// As [`crate::ratelib_unwired::jina`]'s handle builder.
pub fn reaction_handle(
    ins: &[&str],
    outs: &[&str],
    reaction_flag: char,
) -> Result<String, RatesError> {
    get1_reaction_handle(ins, outs, false, reaction_flag)
}

/// Reverse reaction handle (`reverse_reaction_handle`,
/// `reaclib_support.f90:381-389`), flag `'-'`.
///
/// # Errors
/// As [`reaction_handle`].
pub fn reverse_reaction_handle(
    ins: &[&str],
    outs: &[&str],
) -> Result<String, RatesError> {
    get1_reaction_handle(ins, outs, true, '-')
}

/// `get_reaction_handle` (`reaclib_support.f90:391-399`).
///
/// # Errors
/// As [`reaction_handle`].
pub fn get_reaction_handle(
    ins: &[&str],
    outs: &[&str],
    reaction_flag: char,
) -> Result<String, RatesError> {
    get1_reaction_handle(ins, outs, false, reaction_flag)
}

/// `get_reverse_reaction_handle` (`reaclib_support.f90:401-409`).
///
/// # Errors
/// As [`reaction_handle`].
pub fn get_reverse_reaction_handle(
    ins: &[&str],
    outs: &[&str],
) -> Result<String, RatesError> {
    get1_reaction_handle(ins, outs, true, '-')
}

/// `reaclib_create_handle` (`rates_lib.f90:512-519`), flag `'-'`.
///
/// # Errors
/// As [`reaction_handle`].
pub fn reaclib_create_handle(
    ins: &[&str],
    outs: &[&str],
) -> Result<String, RatesError> {
    reaction_handle(ins, outs, '-')
}

/// `reaclib_create_ec_handle` (`rates_lib.f90:521-528`), flag `'e'`.
///
/// # Errors
/// As [`reaction_handle`].
pub fn reaclib_create_ec_handle(
    ins: &[&str],
    outs: &[&str],
) -> Result<String, RatesError> {
    reaction_handle(ins, outs, 'e')
}

/// `reaclib_create_wk_handle` (`rates_lib.f90:530-537`), flag `'w'`.
///
/// # Errors
/// As [`reaction_handle`].
pub fn reaclib_create_wk_handle(
    ins: &[&str],
    outs: &[&str],
) -> Result<String, RatesError> {
    reaction_handle(ins, outs, 'w')
}

/// `reaclib_create_reverse_handle` (`rates_lib.f90:539-546`).
///
/// # Errors
/// As [`reaction_handle`].
pub fn reaclib_create_reverse_handle(
    ins: &[&str],
    outs: &[&str],
) -> Result<String, RatesError> {
    reverse_reaction_handle(ins, outs)
}

/// `create_reaction_handle` (`rates_lib.f90:559-572`).
///
/// # Errors
/// As [`reaction_handle`].
pub fn create_reaction_handle(
    ins: &[&str],
    outs: &[&str],
    reverse: bool,
    reaction_flag: char,
) -> Result<String, RatesError> {
    get1_reaction_handle(ins, outs, reverse, reaction_flag)
}

// ---------------------------------------------------------------------------
// rates_support.f90: do_eval_reaclib_21 / do_eval_reaclib_22
// ---------------------------------------------------------------------------

/// Rate and reverse rate of a REACLIB two-body reaction, as
/// `get_reaclib_rate_and_dlnT` returns them
/// (`lambda, dlambda_dlnT, rlambda, drlambda_dlnT`,
/// `rates_support.f90:610`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReaclibRateAndDlnT {
    /// `lambda`.
    pub lambda: f64,
    /// `dlambda_dlnT`.
    pub dlambda_dln_t: f64,
    /// `rlambda`.
    pub rlambda: f64,
    /// `drlambda_dlnT`.
    pub drlambda_dln_t: f64,
}

/// `do_eval_reaclib_21` (`rates_support.f90:602-650`): `rate_raw` and
/// `reverse_rate_raw` hold `(rate, d/dT, d/dRho)` (`i_rate`, `i_rate_dT`,
/// `i_rate_dRho`, `rates_def.f90:700-703`) for the 1-based reaction `ir` at
/// `temp` (K) and `den` (g cm^-3); the REACLIB values come from
/// [`get_reaclib_rate_and_dlnt`]. The products take the operand order of
/// `rates_support.o` (`den*lambda`, `den*dlambda_dlnT`) so a NaN operand
/// propagates as on the reference host.
///
/// # Errors
/// Those of [`get_reaclib_rate_and_dlnt`], with the outputs unchanged; and
/// [`RatesError::InvalidOption`] where upstream returns `ierr = -1` for a
/// density exponent other than 1 (`rates_support.f90:619-622`).
pub fn do_eval_reaclib_21(
    ir: usize,
    temp: f64,
    den: f64,
    rate_raw: &mut [f64; 3],
    reverse_rate_raw: &mut [f64; 3],
) -> Result<(), RatesError> {
    let rates = get_reaclib_rate_and_dlnt(ir, temp)?;
    check_rho_exponent_one(ir, "rates_support.f90:619-622")?;
    rate_raw[0] = f_mul_mesa(den, rates.lambda);
    rate_raw[1] = f_div_mesa(f_mul_mesa(den, rates.dlambda_dln_t), temp);
    rate_raw[2] = rates.lambda;
    reverse_rate_raw[0] = rates.rlambda;
    reverse_rate_raw[1] = f_div_mesa(rates.drlambda_dln_t, temp);
    reverse_rate_raw[2] = 0.0;
    Ok(())
}

/// `do_eval_reaclib_22` (`rates_support.f90:653-702`); see
/// [`do_eval_reaclib_21`]. Operand order from `rates_support.o`:
/// `den*lambda`, `dlambda_dlnT*den`, `den*rlambda`, `den*drlambda_dlnT`.
///
/// # Errors
/// As [`do_eval_reaclib_21`] (`rates_support.f90:670-673`).
pub fn do_eval_reaclib_22(
    ir: usize,
    temp: f64,
    den: f64,
    rate_raw: &mut [f64; 3],
    reverse_rate_raw: &mut [f64; 3],
) -> Result<(), RatesError> {
    let rates = get_reaclib_rate_and_dlnt(ir, temp)?;
    check_rho_exponent_one(ir, "rates_support.f90:670-673")?;
    rate_raw[0] = f_mul_mesa(den, rates.lambda);
    rate_raw[1] = f_div_mesa(f_mul_mesa(rates.dlambda_dln_t, den), temp);
    rate_raw[2] = rates.lambda;
    reverse_rate_raw[0] = f_mul_mesa(den, rates.rlambda);
    reverse_rate_raw[1] =
        f_div_mesa(f_mul_mesa(den, rates.drlambda_dln_t), temp);
    reverse_rate_raw[2] = rates.rlambda;
    Ok(())
}

/// `reaction_ye_rho_exponents(2,ir) /= 1` gives `ierr = -1`.
fn check_rho_exponent_one(ir: usize, at: &str) -> Result<(), RatesError> {
    let rho_exp = RatesCatalog::builtin().reaction_by_id(ir)?.rho_exp;
    if rho_exp != 1 {
        return Err(RatesError::InvalidOption(format!(
            "reaction_ye_rho_exponents(2,{ir}) = {rho_exp} /= 1 ({at})"
        )));
    }
    Ok(())
}

/// `rates_eval_reaclib_21` (`rates_lib.f90:314-324`).
///
/// # Errors
/// As [`do_eval_reaclib_21`].
pub fn rates_eval_reaclib_21(
    ir: usize,
    temp: f64,
    den: f64,
    rate_raw: &mut [f64; 3],
    reverse_rate_raw: &mut [f64; 3],
) -> Result<(), RatesError> {
    do_eval_reaclib_21(ir, temp, den, rate_raw, reverse_rate_raw)
}

/// `rates_eval_reaclib_22` (`rates_lib.f90:326-336`).
///
/// # Errors
/// As [`do_eval_reaclib_22`].
pub fn rates_eval_reaclib_22(
    ir: usize,
    temp: f64,
    den: f64,
    rate_raw: &mut [f64; 3],
    reverse_rate_raw: &mut [f64; 3],
) -> Result<(), RatesError> {
    do_eval_reaclib_22(ir, temp, den, rate_raw, reverse_rate_raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_rattab_range_default_has_expected_point_count() {
        let r = set_rattab_range(5.30102999566398, 10.301029995664);
        // 2000*(10.301029995664 - 5.30102999566398) + 1 = 10001 (+ rounding
        // below 1 truncates), step = (thi - tlo)/(nrattab - 1).
        assert_eq!(r.nrattab, 10001);
        assert!((r.tstp - 5.0 / 10000.0).abs() < 1e-12);
    }

    #[test]
    fn set_rattab_range_degenerate_collapses_to_one_point() {
        let r = set_rattab_range(7.0, 7.0 + 1e-8);
        assert_eq!(r.nrattab, 1);
        assert_eq!(r.thi, 7.0);
        assert_eq!(r.tstp, 0.0);
    }

    #[test]
    fn num_reaction_io_counts() {
        assert_eq!(get_num_reaction_inputs(&[1, 4, 1, 1, 0, 0]), 2);
        assert_eq!(get_num_reaction_inputs(&[1, 4, 1, 1, 2, 5]), 3);
        assert_eq!(get_num_reaction_inputs(&[0; 6]), 0);
        assert_eq!(get_num_reaction_outputs(&[1, 4, 1, 1, 1, 2, 1, 3]), 4);
        assert_eq!(get_num_reaction_outputs(&[1, 4, 1, 1, 0, 0, 0, 0]), 2);
    }

    #[test]
    fn screening_option_names_follow_upstream_codes() {
        assert_eq!(screening_option_str(0).unwrap(), "no_screening");
        assert_eq!(screening_option_str(2).unwrap(), "extended");
        assert_eq!(screening_option_str(3).unwrap(), "salpeter");
        assert_eq!(screening_option_str(4).unwrap(), "chugunov");
        assert_eq!(screening_option_str(5).unwrap(), "other_screening");
        assert!(screening_option_str(1).is_err());
    }

    #[test]
    fn symmetry_weights() {
        assert_eq!(set_weight(1, 1, 1, 1), 1.0 / 24.0);
        assert_eq!(set_weight(1, 1, 1, 2), 1.0 / 6.0);
        assert_eq!(set_weight(1, 1, 2, 2), 1.0 / 4.0);
        assert_eq!(set_weight(1, 1, 2, 3), 1.0 / 2.0);
        assert_eq!(set_weight(-1, -2, -3, -4), 1.0);
    }

    #[test]
    fn network_information_bookmarks() {
        let i = set_up_network_information(&[1, 1, 4, 4, 4, 5]).unwrap();
        assert_eq!(i.nchapters_included, 3);
        assert_eq!(&i.chapters_present[..3], &[1, 4, 5]);
        assert_eq!((i.bookmarks[0][0], i.bookmarks[1][0]), (1, 2));
        assert_eq!((i.bookmarks[0][3], i.bookmarks[1][3]), (3, 5));
        assert_eq!((i.bookmarks[0][4], i.bookmarks[1][4]), (6, 6));
        assert!(set_up_network_information(&[]).is_err());
    }

    #[test]
    fn skip_warnings_requires_name_tokens() {
        let names =
            create_skip_warnings_dict("! c\nr_h1_wk_neut r_he4_wk\n").unwrap();
        assert_eq!(names, vec!["r_h1_wk_neut", "r_he4_wk"]);
        assert!(create_skip_warnings_dict("(").is_err());
    }
}
