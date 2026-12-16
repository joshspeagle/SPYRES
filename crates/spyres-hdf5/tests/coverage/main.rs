// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted branch, format, conversion, filter, and error-path coverage
//! tests for `spyres-hdf5` (`COV3c-1`, Refs #345).

#![forbid(unsafe_code)]

mod builder;
mod container_filters_elink;
mod convert_nbit_scale;
