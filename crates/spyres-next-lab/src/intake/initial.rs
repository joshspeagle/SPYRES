// SPDX-License-Identifier: GPL-3.0-or-later
//! The starting values MESA gives array controls before it reads its
//! defaults files (`#2225`), and how those files cover each array.
//!
//! MESA's readers set some arrays as a whole and then include the
//! defaults files (`set_default_controls`, `star/private/ctrls_io.f90:
//! 714-764`; `set_default_star_job_controls`,
//! `star/private/star_job_ctrls_io.f90:1120-1131`), so an element that no
//! defaults line names keeps that starting value. Here the value of
//! element `k` is the starting value, then every defaults line that
//! covers `k`, in file order ([`super::read::Defaults::value`]). An array
//! whose defaults lines leave elements uncovered and which has no
//! starting value here and no entry in [`LISTED`] is refused when the
//! defaults are loaded: its other elements would be a guess.

use std::collections::{BTreeSet, HashMap};

use spyres_schema::{ControlType, ControlValue};

/// A starting value as MESA's reader writes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Init {
    /// `''`.
    Blank,
    /// The integer literal `0` (a real array takes `0.0`).
    Zero,
    /// A real literal (`0d0`, `1d0`).
    Real(f64),
    /// `.FALSE.` / `.false.`.
    False,
}

impl Init {
    /// The value for a member of type `t` (`None`: as the literal reads).
    #[must_use]
    pub fn value(self, t: Option<ControlType>) -> ControlValue {
        match self {
            Self::Blank => ControlValue::String(String::new()),
            Self::Zero if t == Some(ControlType::Float) => {
                ControlValue::Float(0.0)
            }
            Self::Zero => ControlValue::Integer(0),
            Self::Real(x) => ControlValue::Float(x),
            Self::False => ControlValue::Logical(false),
        }
    }
}

/// Every array MESA's readers set as a whole before the defaults files:
/// `(group, member in lower case, value, source line)`, the line in
/// `star/private/ctrls_io.f90` for `controls` and
/// `star/private/star_job_ctrls_io.f90` for `star_job`. `&eos` and
/// `&kap` have none (`eos/private/eos_ctrls_io.f90:360-362`,
/// `kap/private/kap_ctrls_io.f90:222-224`).
pub const START: &[(&str, &str, Init, usize)] = &[
    (
        "controls",
        "xa_central_lower_limit_species",
        Init::Blank,
        716,
    ),
    ("controls", "xa_central_lower_limit", Init::Zero, 717),
    (
        "controls",
        "xa_central_upper_limit_species",
        Init::Blank,
        718,
    ),
    ("controls", "xa_central_upper_limit", Init::Zero, 719),
    (
        "controls",
        "xa_surface_lower_limit_species",
        Init::Blank,
        720,
    ),
    ("controls", "xa_surface_lower_limit", Init::Zero, 721),
    (
        "controls",
        "xa_surface_upper_limit_species",
        Init::Blank,
        722,
    ),
    ("controls", "xa_surface_upper_limit", Init::Zero, 723),
    (
        "controls",
        "xa_average_lower_limit_species",
        Init::Blank,
        724,
    ),
    ("controls", "xa_average_lower_limit", Init::Zero, 725),
    (
        "controls",
        "xa_average_upper_limit_species",
        Init::Blank,
        726,
    ),
    ("controls", "xa_average_upper_limit", Init::Zero, 727),
    ("controls", "trace_history_value_name", Init::Blank, 729),
    ("controls", "accretion_species_id", Init::Blank, 730),
    ("controls", "accretion_species_xa", Init::Zero, 731),
    ("controls", "mesh_logx_species", Init::Blank, 732),
    ("controls", "mesh_logx_min_for_extra", Init::Zero, 733),
    ("controls", "mesh_dlogx_dlogp_extra", Init::Zero, 734),
    ("controls", "mesh_dlogx_dlogp_full_on", Init::Zero, 735),
    ("controls", "mesh_dlogx_dlogp_full_off", Init::Zero, 736),
    ("controls", "xa_function_species", Init::Blank, 738),
    ("controls", "xa_function_weight", Init::Zero, 739),
    ("controls", "xa_function_param", Init::Zero, 740),
    ("controls", "xa_mesh_delta_coeff", Init::Zero, 741),
    (
        "controls",
        "diffusion_class_representative",
        Init::Blank,
        743,
    ),
    ("controls", "diffusion_class_a_max", Init::Zero, 744),
    (
        "controls",
        "diffusion_class_typical_charge",
        Init::Zero,
        745,
    ),
    ("controls", "diffusion_class_factor", Init::Zero, 746),
    ("controls", "x_character_ctrl", Init::Blank, 748),
    ("controls", "predictive_mix", Init::False, 750),
    ("controls", "predictive_zone_type", Init::Blank, 751),
    ("controls", "predictive_zone_loc", Init::Blank, 752),
    ("controls", "predictive_bdy_loc", Init::Blank, 753),
    ("controls", "predictive_bdy_q_min", Init::Real(0.0), 754),
    ("controls", "predictive_bdy_q_max", Init::Real(1.0), 755),
    (
        "controls",
        "predictive_superad_thresh",
        Init::Real(0.0),
        756,
    ),
    ("controls", "predictive_avoid_reversal", Init::Blank, 757),
    ("controls", "predictive_limit_ingestion", Init::Blank, 758),
    (
        "controls",
        "predictive_ingestion_factor",
        Init::Real(0.0),
        759,
    ),
    (
        "star_job",
        "required_termination_code_string",
        Init::Blank,
        1121,
    ),
    ("star_job", "extras_ipar", Init::Zero, 1122),
    ("star_job", "extras_rpar", Init::Zero, 1123),
    ("star_job", "extras_cpar", Init::Blank, 1124),
    ("star_job", "extras_lpar", Init::False, 1125),
    ("star_job", "special_rate_factor", Init::Real(1.0), 1126),
    ("star_job", "filename_of_special_rate", Init::Blank, 1127),
    ("star_job", "reaction_for_special_factor", Init::Blank, 1128),
];

/// Arrays without a starting value whose defaults lines name every
/// element: `(group, member, length, declaration)`.
pub const LISTED: &[(&str, &str, usize, &str)] = &[(
    "controls",
    "fgong_header",
    4,
    "star_data/private/star_controls.inc:205",
)];

/// The starting value of `group`/`name`, if MESA's reader sets one.
#[must_use]
pub fn start(group: &str, name: &str) -> Option<Init> {
    START
        .iter()
        .find(|(g, n, _, _)| *g == group && *n == name)
        .map(|(_, _, v, _)| *v)
}

/// The elements of one member that the lines of a defaults file name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Cover {
    /// A line without a subscript or with `(:)`.
    pub whole: bool,
    /// The lowest start `a` of an open range `(a:)` or `(a:name)`.
    pub open_from: Option<usize>,
    /// Elements named one by one or by a closed range.
    pub listed: BTreeSet<usize>,
}

impl Cover {
    /// Whether every element from 1 on is named.
    #[must_use]
    pub fn all(&self) -> bool {
        self.whole
            || self
                .open_from
                .is_some_and(|a| (1..a).all(|i| self.listed.contains(&i)))
    }

    /// Whether elements `1..=n` are all named.
    #[must_use]
    pub fn first(&self, n: usize) -> bool {
        self.all() || (1..=n).all(|i| self.listed.contains(&i))
    }

    fn add(&mut self, sub: Option<&str>) {
        let Some(sub) = sub.map(str::trim) else {
            self.whole = true;
            return;
        };
        if sub == ":" {
            self.whole = true;
            return;
        }
        match sub.split_once(':') {
            None => {
                if let Ok(k) = sub.parse() {
                    self.listed.insert(k);
                }
            }
            Some((a, b)) => {
                let a: usize = a.trim().parse().unwrap_or(1);
                match b.trim().parse::<usize>() {
                    Ok(b) => self.listed.extend(a..=b),
                    // `(a:)` or `(a:num_x_ctrls)`: to the end.
                    Err(_) => {
                        self.open_from =
                            Some(self.open_from.map_or(a, |o| o.min(a)));
                    }
                }
            }
        }
    }
}

/// The text of `line` before a `!` that is outside quotes.
fn code(line: &str) -> &str {
    let mut quote = None;
    for (i, c) in line.char_indices() {
        match (quote, c) {
            (None, '\'' | '"') => quote = Some(c),
            (Some(q), c) if c == q => quote = None,
            (None, '!') => return &line[..i],
            _ => {}
        }
    }
    line
}

/// The left side of an assignment line: the member in lower case and its
/// subscript, if any.
fn target(line: &str) -> Option<(String, Option<String>)> {
    let c = code(line).trim();
    let eq = c.find('=')?;
    let lhs = c[..eq].trim();
    let (name, sub) = match lhs.find('(') {
        Some(p) => (
            &lhs[..p],
            Some(lhs[p + 1..].trim_end_matches(')').trim().to_owned()),
        ),
        None => (lhs, None),
    };
    let name = name.trim();
    let ok = name
        .chars()
        .next()
        .is_some_and(|ch| ch.is_ascii_alphabetic())
        && name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_');
    ok.then(|| (name.to_ascii_lowercase(), sub))
}

/// How the assignments of defaults-file text `text` cover each member.
#[must_use]
pub fn covers(text: &str) -> HashMap<String, Cover> {
    let mut out: HashMap<String, Cover> = HashMap::new();
    for line in text.lines() {
        if let Some((name, sub)) = target(line) {
            out.entry(name).or_default().add(sub.as_deref());
        }
    }
    out
}

/// The `(:)` assignments of a Fortran routine named `routine` in
/// `source` as `(member in lower case, right-hand side, line)`, for the
/// check of [`START`] against MESA's source.
#[must_use]
pub fn whole_array_assignments(
    source: &str,
    routine: &str,
) -> Vec<(String, String, usize)> {
    let mut inside = false;
    let mut out = Vec::new();
    for (i, line) in source.lines().enumerate() {
        let lower = code(line).trim().to_ascii_lowercase();
        if lower.starts_with("subroutine ")
            && lower["subroutine ".len()..].trim() == routine
        {
            inside = true;
            continue;
        }
        if inside && lower.starts_with("end subroutine") {
            break;
        }
        if !inside {
            continue;
        }
        if let Some((name, Some(sub))) = target(line) {
            if sub == ":" {
                let c = code(line);
                let rhs = c[c.find('=').unwrap_or(0) + 1..].trim().to_owned();
                out.push((name, rhs, i + 1));
            }
        }
    }
    out
}
