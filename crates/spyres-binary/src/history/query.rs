// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim ports of remaining `binary/private/binary_history.f90`
//! query and formatting helpers (`how_many_binary_history_columns`,
//! `do_get_data_for_binary_history_columns`,
//! `do_binary_history_info::write_integer`, `get_binary_history_specs`,
//! `get_binary_history_values`, `get1_binary_hist_value`).

use std::fmt::Write as _;

use spyres_star::{
    format_mesa_header_str_width, write_mesa_int_width, MesaCellValue,
    StarError,
};

use crate::history::columns::{
    parse_binary_history_columns, BinaryHistoryColumnSpec,
};
use crate::history::eval::evaluate_binary_history_row;
use crate::step::extras::BinaryExtras;
use crate::system::system::BinarySystem;

/// Output returned by [`get_binary_history_values`]
/// (`binary/private/binary_history.f90:795-830`).
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryHistoryValuesResult {
    /// Whether each slot holds an integer (`is_int_value`).
    pub is_int_value: Vec<bool>,
    /// Integer values for integer columns (`int_values`).
    pub int_values: Vec<i64>,
    /// Floating-point values for real columns (`values`).
    pub values: Vec<f64>,
    /// Whether resolving or evaluating each slot failed (`failed_to_find_value`).
    pub failed_to_find_value: Vec<bool>,
}

/// Returns the number of active binary history column specifications
/// (`how_many_binary_history_columns`,
/// `binary/private/binary_history.f90:33-53`).
#[must_use]
pub fn how_many_binary_history_columns(
    specs: Option<&[BinaryHistoryColumnSpec]>,
) -> usize {
    specs.map_or(0, <[_]>::len)
}

/// Evaluates all binary history columns for `sys` without writing to disk
/// (`write_flag = .false.`, `do_get_data_for_binary_history_columns`,
/// `binary/private/binary_history.f90:100-106`).
///
/// # Errors
/// Propagates [`StarError`] from [`evaluate_binary_history_row`].
pub fn do_get_data_for_binary_history_columns(
    sys: &BinarySystem,
    specs: &[BinaryHistoryColumnSpec],
) -> Result<Vec<(String, MesaCellValue)>, StarError> {
    evaluate_binary_history_row(sys, specs)
}

/// Three-pass integer header/column formatter nested helper
/// (`do_binary_history_info::write_integer`,
/// `binary/private/binary_history.f90:454-467`).
///
/// - `pass == 1`: increments `col` and appends `col` formatted in `width`.
/// - `pass == 2`: appends `name` formatted in `width`.
/// - `pass == 3`: appends `val` formatted in `width`.
pub fn write_integer(
    out: &mut String,
    col: &mut usize,
    pass: i32,
    name: &str,
    val: i64,
    width: usize,
) {
    if pass == 1 {
        *col += 1;
        let col_i64 = i64::try_from(*col).unwrap_or(i64::MAX);
        write_mesa_int_width(out, col_i64, width);
    } else if pass == 2 {
        let _ = write!(out, "{} ", format_mesa_header_str_width(name, width));
    } else if pass == 3 {
        write_mesa_int_width(out, val, width);
    }
}

/// Resolves an array of binary history column name strings into optional
/// [`BinaryHistoryColumnSpec`] entries (`None` when invalid/empty)
/// (`get_binary_history_specs`, `binary/private/binary_history.f90:751-792`).
#[must_use]
pub fn get_binary_history_specs(
    names: &[&str],
    _report: bool,
) -> Vec<Option<BinaryHistoryColumnSpec>> {
    let mut specs = Vec::with_capacity(names.len());
    for &raw in names {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            specs.push(None);
            continue;
        }
        match parse_binary_history_columns(trimmed, None) {
            Ok(mut v) if v.len() == 1 => specs.push(v.pop()),
            _ => specs.push(None),
        }
    }
    specs
}

/// Evaluates an array of pre-resolved binary history specifications without
/// including user `run_binary_extras` columns
/// (`get_binary_history_values`, `binary/private/binary_history.f90:795-830`).
#[must_use]
pub fn get_binary_history_values(
    sys: &BinarySystem,
    specs: &[Option<BinaryHistoryColumnSpec>],
) -> BinaryHistoryValuesResult {
    let num = specs.len();
    let mut is_int_value = vec![false; num];
    let mut int_values = vec![0_i64; num];
    let mut values = vec![0.0_f64; num];
    let mut failed_to_find_value = vec![false; num];

    for (i, sp_opt) in specs.iter().enumerate() {
        let Some(sp) = sp_opt else {
            failed_to_find_value[i] = true;
            continue;
        };
        match evaluate_binary_history_row(sys, &[*sp]) {
            Ok(row) => {
                if let Some((_, val)) = row.first() {
                    match *val {
                        MesaCellValue::Int(iv) => {
                            is_int_value[i] = true;
                            int_values[i] = iv;
                        }
                        MesaCellValue::Float(fv) => {
                            is_int_value[i] = false;
                            values[i] = fv;
                        }
                    }
                } else {
                    failed_to_find_value[i] = true;
                }
            }
            Err(_) => {
                failed_to_find_value[i] = true;
            }
        }
    }

    BinaryHistoryValuesResult {
        is_int_value,
        int_values,
        values,
        failed_to_find_value,
    }
}

/// Looks up a single binary history column value by `name`, checking cached
/// standard history values first and then `extras.extra_binary_history_columns`
/// (`get1_binary_hist_value`, `binary/private/binary_history.f90:832-878`).
#[must_use]
pub fn get1_binary_hist_value<E: BinaryExtras + ?Sized>(
    sys: &BinarySystem,
    cached_row: Option<&[(String, MesaCellValue)]>,
    extras: Option<&E>,
    name: &str,
) -> Option<f64> {
    if let Some(row) = cached_row {
        if let Some((_, cell)) = row.iter().find(|(k, _)| k == name) {
            return Some(match *cell {
                MesaCellValue::Int(iv) => iv as f64,
                MesaCellValue::Float(fv) => fv,
            });
        }
    }
    if let Some(ex) = extras {
        for (extra_name, val) in ex.extra_binary_history_columns(sys) {
            if extra_name == name {
                return Some(val);
            }
        }
    }
    None
}

impl BinarySystem {
    /// `data_for_binary_history_columns`
    /// (`binary/private/binary_history.f90:56-90`) for the
    /// `get1_hist_value` of star `idx` (`star/private/history.f90:
    /// 3315-3333`): evaluated only when that star traces a name that is not
    /// one of its history columns and the run resolved
    /// [`BinarySystem::history_column_specs`]. Integer columns are returned
    /// as reals (`vals(j) = int_val`, `:83-84`).
    ///
    /// # Errors
    /// Propagates [`StarError`] from [`evaluate_binary_history_row`]
    /// (upstream's `ierr` from `binary_history_getval`, `:79-82`).
    pub fn binary_history_values_for_get1(
        &self,
        idx: usize,
    ) -> Result<Option<spyres_star::io::terminal::BinaryHistoryValues>, StarError>
    {
        let Some(specs) = self.history_column_specs.as_deref() else {
            return Ok(None);
        };
        if !self
            .star_ref(idx)
            .is_some_and(spyres_star::io::terminal::trace_history_needs_get1)
        {
            return Ok(None);
        }
        let columns = evaluate_binary_history_row(self, specs)?
            .into_iter()
            .map(|(name, v)| {
                let val = match v {
                    // `vals(j) = int_val` converts the integer to `real(dp)`.
                    #[allow(clippy::cast_precision_loss)]
                    MesaCellValue::Int(i) => i as f64,
                    MesaCellValue::Float(x) => x,
                };
                (name, val)
            })
            .collect();
        Ok(Some(spyres_star::io::terminal::BinaryHistoryValues {
            columns,
            in_star_history: self.controls.append_to_star_history,
        }))
    }
}

#[cfg(test)]
mod tests {
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{
        load_zams_model, MesaCellValue, StarControls, StarJobControls,
    };

    use super::{
        do_get_data_for_binary_history_columns, get1_binary_hist_value,
        get_binary_history_specs, get_binary_history_values,
        how_many_binary_history_columns, write_integer,
    };
    use crate::step::extras::{BinaryExtras, DefaultBinaryExtras};
    use crate::system::system::BinarySystem;

    struct OneExtraCol;
    impl BinaryExtras for OneExtraCol {
        fn extra_binary_history_columns(
            &self,
            _bin: &BinarySystem,
        ) -> Vec<(String, f64)> {
            vec![(String::from("my_extra"), 42.5)]
        }
    }

    #[test]
    fn smoke_binary_history_query() {
        let mut donor = load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .unwrap();
        set_phot_info(&mut donor);
        let mut sys =
            BinarySystem::new_point_mass(donor, 1.0, 5.0, 0.0, false, 0.0);
        sys.model_number = 5;

        assert_eq!(how_many_binary_history_columns(None), 0);
        let specs = get_binary_history_specs(&["model_number", "nope"], false);
        assert_eq!(specs.len(), 2);
        assert!(specs[0].is_some());
        assert!(specs[1].is_none());

        let valid = vec![specs[0].unwrap()];
        assert_eq!(how_many_binary_history_columns(Some(&valid)), 1);
        let data =
            do_get_data_for_binary_history_columns(&sys, &valid).unwrap();
        assert_eq!(data[0].1, MesaCellValue::Int(5));

        let vals = get_binary_history_values(&sys, &specs);
        assert!(vals.is_int_value[0]);
        assert_eq!(vals.int_values[0], 5);
        assert!(vals.failed_to_find_value[1]);

        let got = get1_binary_hist_value::<DefaultBinaryExtras>(
            &sys,
            Some(&data),
            None,
            "model_number",
        );
        assert_eq!(got, Some(5.0));
        assert_eq!(
            get1_binary_hist_value(
                &sys,
                Some(&data),
                Some(&OneExtraCol),
                "my_extra"
            ),
            Some(42.5)
        );

        let (mut s1, mut col) = (String::new(), 0);
        write_integer(&mut s1, &mut col, 1, "col1", 7, 10);
        assert_eq!(col, 1);
        assert_ne!(s1, "");
    }
}
