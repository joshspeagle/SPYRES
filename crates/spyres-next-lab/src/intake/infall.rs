// SPDX-License-Identifier: GPL-3.0-or-later
//! The settings of `fe_core_infall` (`#2225`, the 12M keys, patch D).
//!
//! `fe_core_infall_limit` is a stop of the engine's table
//! (`spyres_next_star::stops::KINDS`, `do_one_utils.f90:1101-1113`) and is
//! classed with the other stops. The two settings here change the value
//! it tests, which `do_report` forms (`star/private/report.f90:376-420`,
//! [`spyres_next_star::report::Report::fe_core_infall`]):
//!
//! - `fe_core_infall_mass` (Msun): the mass inside the iron core that must
//!   be falling in before the value is set (`report.f90:411`, `415`);
//! - `report_max_infall_inside_fe_core`: the fastest infall inside the
//!   iron core, or anywhere in the star (`report.f90:410-418`). Its name
//!   starts with `report_`, which the output-only prefixes would class
//!   inert, so it is classed here first.

use spyres_next_star::recipe::StarConfig;

use spyres_schema::ControlValue;

use super::table::Values;
use super::Class;

/// The settings classed here.
pub(crate) const KEYS: &[&str] = &[
    "fe_core_infall_mass",
    "report_max_infall_inside_fe_core",
    "he_core_boundary_h1_fraction",
    "co_core_boundary_he4_fraction",
    "fe_core_boundary_si28_fraction",
];

const REPORT: &str = "the value fe_core_infall_limit tests";

/// The class of `name`, setting `cfg.report`; `None` for other names.
pub(crate) fn classify(
    group: &str,
    name: &str,
    v: &dyn Values,
    cfg: &mut StarConfig,
) -> Option<Class> {
    if group != "controls" || !KEYS.contains(&name) {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let value = match v.get(group, name, 1) {
        Some(ControlValue::Integer(i)) => Some(ControlValue::Float(i as f64)),
        x => x,
    };
    Some(match (name, value) {
        ("fe_core_infall_mass", Some(ControlValue::Float(m))) => {
            cfg.report.fe_core_infall_mass = m;
            Class::Honoured(format!(
                "{REPORT}: {m} Msun must fall in inside the iron core \
                 (report.f90:411, 415)"
            ))
        }
        (
            "report_max_infall_inside_fe_core",
            Some(ControlValue::Logical(b)),
        ) => {
            cfg.report.report_max_infall_inside_fe_core = b;
            Class::Honoured(format!(
                "{REPORT}: the fastest infall {} (report.f90:410-418)",
                if b {
                    "inside the iron core"
                } else {
                    "anywhere"
                }
            ))
        }
        ("he_core_boundary_h1_fraction", Some(ControlValue::Float(f)))
            if f.is_finite() =>
        {
            cfg.report.he_core_boundary_h1_fraction = f;
            Class::Honoured(format!(
                "he_core_mass boundary h1 fraction = {f} (report.f90:1145-1160)"
            ))
        }
        ("co_core_boundary_he4_fraction", Some(ControlValue::Float(f)))
            if f.is_finite() =>
        {
            cfg.report.co_core_boundary_he4_fraction = f;
            Class::Honoured(format!(
                "co_core_mass boundary he4 fraction = {f} \
                 (report.f90:1120-1140)"
            ))
        }
        ("fe_core_boundary_si28_fraction", Some(ControlValue::Float(f)))
            if f.is_finite() =>
        {
            cfg.report.fe_core_boundary_si28_fraction = f;
            Class::Honoured(format!(
                "fe_core_mass boundary si28 fraction = {f} \
                 (report.f90:1100-1120)"
            ))
        }
        (n, x) => Class::Refused {
            key: n.to_owned(),
            why: format!("unreadable value {x:?}"),
        },
    })
}
