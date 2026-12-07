// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired public ionization table plot-file helper
//! (`ionization/public/ionization_lib.f90:86-89`).
//!
//! Upstream `ion_table_plot::do_create_table_plot_files` generates offline
//! ASCII diagnostic grids under `./plot_data` via Fortran file I/O and is
//! marked `N/A` in `port_status_na/ionization.toml`. This module provides the
//! side-effect-free callback forwarding entry point for
//! `ionization_lib::create_table_plot_files` without altering live paths.

use crate::IonError;

/// Forwards diagnostic plot-file generation to a caller-supplied
/// `do_create_table_plot_files` implementation
/// (`ionization/public/ionization_lib.f90:86-89`).
///
/// # Errors
/// Propagates any [`IonError`] returned by the `do_create_table_plot_files`
/// callback.
pub fn create_table_plot_files<F>(
    do_create_table_plot_files: F,
) -> Result<(), IonError>
where
    F: FnOnce() -> Result<(), IonError>,
{
    do_create_table_plot_files()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_create_table_plot_files_invokes_callback() {
        let mut called = 0_usize;
        let res = create_table_plot_files(|| {
            called += 1;
            Ok(())
        });
        assert_eq!(res, Ok(()));
        assert_eq!(called, 1);

        let err =
            create_table_plot_files(|| Err(IonError::Io("disk full".into())));
        assert!(matches!(err, Err(IonError::Io(_))));
    }
}
