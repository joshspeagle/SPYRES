// SPDX-License-Identifier: GPL-3.0-or-later
//! Asteroseismic optimization drivers, track execution, and suite runner.

#[doc(hidden)]
pub mod best_report;
pub mod driver;
pub mod e2e;
pub mod extras_support_unwired;
pub(crate) mod methods;
pub mod powell_grid;
pub mod run_support_unwired;
#[doc(hidden)]
pub mod sample_io;
pub mod simplex;
#[doc(hidden)]
pub mod track_extras;
