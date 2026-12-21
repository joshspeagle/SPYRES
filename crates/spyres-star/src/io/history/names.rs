// SPDX-License-Identifier: GPL-3.0-or-later
//! `s% number_of_history_columns` and `s% history_names_dict`: the column
//! count check of `do_history_info` (`star/private/history.f90:130-151`), the
//! dictionary `do_name` fills (`:584-595`), and the lookup of
//! `get1_hist_value` (`:3266-3337`).

use crate::state::model::StarModel;

/// History column bookkeeping kept on [`StarModel`] between rows.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct HistoryNames {
    /// `s% number_of_history_columns` (`-1` from `set_starting_star_data`,
    /// `star/private/init.f90:581`).
    pub number_of_history_columns: i64,
    /// `s% history_names_dict`: `(name, 1-based column)` in definition order;
    /// not written to photos (only `history_names` is, `photo_out.f90:148-156`).
    #[serde(skip)]
    pub dict: Vec<(String, usize)>,
    /// `do_get_data_for_history_columns` for the terminal trace cleared
    /// `need_to_set_history_names_etc` (`star/private/history.f90:499`),
    /// where upstream also defined the names (`:591-592`); the next row's
    /// [`define_history_names`] defines them.
    #[serde(skip)]
    pub define_on_next_row: bool,
}

impl Default for HistoryNames {
    fn default() -> Self {
        Self {
            number_of_history_columns: -1,
            dict: Vec::new(),
            define_on_next_row: false,
        }
    }
}

impl HistoryNames {
    /// `integer_dict_define(s% history_names_dict, col_name, j, ierr)`: a key
    /// already present takes the new value.
    fn define(&mut self, name: &str, j: usize) {
        let key = name.trim_end();
        if let Some(e) = self.dict.iter_mut().find(|(k, _)| k == key) {
            e.1 = j;
        } else {
            self.dict.push((key.to_owned(), j));
        }
    }

    /// `integer_dict_lookup(s% history_names_dict, name, i, ierr)`.
    #[must_use]
    pub fn lookup(&self, name: &str) -> Option<usize> {
        let key = name.trim_end();
        self.dict.iter().find(|(k, _)| k == key).map(|&(_, j)| j)
    }
}

/// The column-count check of `do_history_info`
/// (`star/private/history.f90:130-151`) for `n` columns: a changed count
/// frees the dictionary and sets `need_to_set_history_names_etc`.
pub fn check_number_of_history_columns(model: &mut StarModel, n: usize) {
    let n = n as i64;
    if model.history_names.number_of_history_columns < 0 {
        model.history_names.number_of_history_columns = n;
    } else if model.history_names.number_of_history_columns != n {
        model.history_names.dict.clear();
        model.history_names.number_of_history_columns = n;
        model.with_internal_controls_diff(
            "history:need_to_set_history_names_etc:l145",
            "star/private/history.f90:130-151",
            |c| c.output.need_to_set_history_names_etc = true,
        );
    }
}

/// `do_name` for every column of the row (`star/private/history.f90:584-595`):
/// defines each name while `need_to_set_history_names_etc` is set. The caller
/// clears the flag afterwards (`:495-499`).
pub fn define_history_names<'a>(
    model: &mut StarModel,
    names: impl IntoIterator<Item = &'a str>,
) {
    if !model.controls.output.need_to_set_history_names_etc
        && !model.history_names.define_on_next_row
    {
        return;
    }
    model.history_names.define_on_next_row = false;
    for (j0, name) in names.into_iter().enumerate() {
        model.history_names.define(name, j0 + 1);
    }
}

/// `get1_hist_value` (`star/private/history.f90:3266-3337`): `Some(val)` when
/// `name` is a defined history column and either `pgstar_hist_vals` holds the
/// stored row (`history.f90:3283-3291`) or one of `extra_cols` / `binary_cols`
/// carries it (`history.f90:3293-3335`).
///
/// `extra_cols` are the current `data_for_extra_history_columns` and
/// `binary_cols` the current `data_for_binary_history_columns` (empty for a
/// single star, `null_how_many_binary_history_columns`,
/// `star/private/init.f90:1184-1187`).
#[must_use]
pub fn get1_hist_value(
    model: &StarModel,
    name: &str,
    extra_cols: &[(String, f64)],
    binary_cols: &[(String, f64)],
) -> Option<f64> {
    // `:3281-3282`: not in the dictionary means not found.
    let i = model.history_names.lookup(name)?;
    if i == 0 {
        return None;
    }
    // `:3283-3291`: read stored `pgstar_hist% vals(i)` row when present.
    if let Some(&val) = model.aux.step_hist.pgstar_hist_vals.get(i - 1) {
        return Some(val);
    }
    let key = name.trim_end();
    // `:3293-3313`, then `:3315-3335`.
    extra_cols
        .iter()
        .chain(binary_cols)
        .find(|(n, _)| n.trim_end() == key)
        .map(|&(_, v)| v)
}

#[cfg(test)]
mod tests {
    use super::{
        check_number_of_history_columns, define_history_names, get1_hist_value,
    };
    use crate::controls::{StarControls, StarJobControls};
    use crate::state::model::StarModel;

    #[test]
    fn changed_column_count_resets_dict_and_sets_names_flag() {
        let mut m = StarModel::new(2, vec![1], StarJobControls::default(), StarControls::default());
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.output.need_to_set_history_names_etc = true;
        }).unwrap();
        check_number_of_history_columns(&mut m, 2);
        define_history_names(&mut m, ["a", "b"]);
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.output.need_to_set_history_names_etc = false;
        }).unwrap();
        assert_eq!(m.history_names.lookup("b"), Some(2));
        check_number_of_history_columns(&mut m, 2);
        assert!(!m.controls.output.need_to_set_history_names_etc);
        check_number_of_history_columns(&mut m, 3);
        assert!(m.controls.output.need_to_set_history_names_etc);
        assert_eq!(m.history_names.lookup("b"), None);
        assert_eq!(m.history_names.number_of_history_columns, 3);
    }

    #[test]
    fn get1_hist_value_needs_a_dict_entry_then_reads_extras_then_binary() {
        let mut m = StarModel::new(2, vec![1], StarJobControls::default(), StarControls::default());
        let extra = vec![(String::from("x1"), 1.5)];
        let binary = vec![(String::from("b1"), 2.5)];
        assert_eq!(get1_hist_value(&m, "x1", &extra, &binary), None);
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.output.need_to_set_history_names_etc = true;
        }).unwrap();
        define_history_names(&mut m, ["star_age", "x1", "b1"]);
        assert_eq!(get1_hist_value(&m, "x1", &extra, &binary), Some(1.5));
        assert_eq!(get1_hist_value(&m, "b1", &extra, &binary), Some(2.5));
        assert_eq!(get1_hist_value(&m, "star_age", &extra, &binary), None);
        m.aux.step_hist.pgstar_hist_vals = vec![42.0, 9.5, 10.5];
        assert_eq!(get1_hist_value(&m, "star_age", &extra, &binary), Some(42.0));
        assert_eq!(get1_hist_value(&m, "x1", &extra, &binary), Some(9.5));
        assert_eq!(get1_hist_value(&m, "b1", &extra, &binary), Some(10.5));
    }
}
