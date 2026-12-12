// SPDX-License-Identifier: GPL-3.0-or-later
//! Upstream MESA `26.4.1` `LOGS/history.data` column parser, evaluator, and
//! incremental flushing file writer (`star/private/history_specs.f90`,
//! `star/private/history.f90`, and `star/defaults/history_columns.list`).

pub mod eval;
pub mod integrals;
pub mod names;
pub mod parser;
pub mod spec_codes;
pub mod specs;
pub mod writer;

pub(crate) use self::eval::{
    eval_min_cell_collapse_time_range, eval_min_dr_div_cs, set_abs_du_div_cs,
};
pub use self::eval::{
    evaluate_star_history_row, evaluate_star_history_row_with_ctx,
    get_history_values, get_iso_val, star_get_history_output,
    star_get_history_output_with_columns,
};
pub use self::parser::{
    default_star_history_specs, get_history_specs, load_star_colors_context,
    parse_star_history_columns, resolve_star_history_columns,
};
pub use self::specs::{
    HistoryColumnSpec, HistoryIsoQuery, MesaCellValue,
    DEFAULT_STAR_HISTORY_COLUMNS_TEXT,
};
pub(crate) use self::writer::validate_extra_header_items;
pub use self::writer::{
    format_star_history_data_line_with_extra, format_star_history_file_header,
    format_star_history_file_header_with_extra,
    format_star_history_file_header_with_extras, IncrementalHistoryWriter,
};
