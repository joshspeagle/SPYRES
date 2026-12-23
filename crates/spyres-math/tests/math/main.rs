// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration test suite `math` for `spyres-math`.

#![forbid(unsafe_code)]

mod crlibm_diff;
mod glibc_cpow_vectors;
mod glibc_exp_pow_vectors;
mod glibc_flt32_vectors;
mod glibc_hypot_vectors;
mod glibc_log_vectors;
mod glibc_trig_vectors;
mod math_core;
mod math_r2_oracles;
mod mesa_26_4_1_vectors;
mod quad;
mod routing_governance;
mod sse_minmax_vectors;
mod x86_nan_rule;
