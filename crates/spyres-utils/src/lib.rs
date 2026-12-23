// SPDX-License-Identifier: GPL-3.0-or-later
//! Core numerical guards, dictionaries, and stream tokenizers for `SPYRES`.
//!
//! This crate ports upstream MESA's `utils` module, providing:
//! - IEEE-754 finiteness checks ([`is_bad`], [`is_bad_slice`], and
//!   [`replace_bad_nums`]) that avoid `0.0 * NaN` propagation.
//! - String-keyed ([`IntegerDict`]) and integer-pair-keyed ([`IntegerIdict`])
//!   dictionaries with duplicate-key reporting.
//! - The stateful stream tokenizer ([`Token`], [`Tokenizer`], [`tokenize`])
//!   used to parse nuclear reaction network (`.net`) definition files.
//! - Fortran floating-point and integer token parsing ([`parse_fortran_float`],
//!   [`is_fortran_float_token`], [`is_integer_token`]).

pub mod bin_codec;
pub mod cache_envelope;
pub mod dict_avl;
pub mod fortran_format;
pub mod fortran_parse;
pub mod fortran_unformatted;
pub mod fortran_write;
pub mod idict_avl;
pub mod nan;
pub mod sha256;
pub mod system_unwired;
pub mod utils_extra;

mod array_utils;
mod dict;
mod env_flags;
mod paths;
mod scratch;
mod tokenize;

pub use array_utils::{
    is_bad, is_bad_slice, remove_underbars, replace_bad_nums, split_line,
};
pub use dict::{IntegerDict, IntegerIdict, MAXLEN_KEY_STRING};
pub use env_flags::{
    is_runtime_cache_disabled, is_zero_skips_opt_out,
    require_zero_skips_enabled,
};
pub use fortran_parse::{
    is_fortran_float_token, is_integer_token, parse_fortran_float,
    parse_output_text, FortranFloatError, OutputRecord,
};
pub use paths::{
    require_mesa_test_input_path, resolve_mesa_test_inputs_dir,
    resolve_spyres_cache_dir, resolve_spyres_data_dir,
    RUNTIME_CACHE_SCHEMA_VERSION,
};
pub use scratch::ScratchTempDir;
pub use tokenize::{tokenize, Records, Token, Tokenizer, TOKEN_BUFFER_LEN};
