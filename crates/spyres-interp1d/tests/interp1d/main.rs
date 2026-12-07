// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration test suite `interp1d` for `spyres-interp1d`.

#![forbid(unsafe_code)]

mod interp1d_161_parity;
mod interp1d_core;
mod exact_autodiff;
mod exact_consistency;
mod exact_module_hex;
mod interp1d_module_hex;
