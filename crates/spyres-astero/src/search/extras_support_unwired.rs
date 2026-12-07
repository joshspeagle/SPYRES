// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim ports of remaining `astero/private/extras_support.f90`
//! routines (`set_current_from_best`, `astero_extras_startup`,
//! `astero_how_many_extra_profile_columns`, and
//! `astero_data_for_extra_profile_columns`).

use spyres_star::controls::StarError;
use spyres_star::inlist::runner::StarExtras;
use spyres_star::state::model::StarModel;

use crate::eval::sample::AsteroSampleResult;

/// Restores current asteroseismic evaluation fields from `best`
/// (`astero/private/extras_support.f90:746-777`).
///
/// Mirrors the exact subset of fields copied in Fortran (`chi2`, `chi2_seismo`,
/// `chi2_spectro`, `delta_nu_model`, `nu_max_model`, `surf_coef1`,
/// `surf_coef2`, matched `l = 0..=3` mode quantities, and separation ratios).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if any slice length in `current` or
/// `best` is smaller than `nl[l]` or `ratios_n`.
pub fn set_current_from_best(
    current: &mut AsteroSampleResult,
    best: &AsteroSampleResult,
    nl: &[usize; 4],
    ratios_n: usize,
) -> Result<(), StarError> {
    current.chi2 = best.chi2;
    current.chi2_seismo = best.chi2_seismo;
    current.chi2_spectro = best.chi2_spectro;

    current.delta_nu_uhz = best.delta_nu_uhz;
    current.nu_max_uhz = best.nu_max_uhz;
    current.surf_coef1 = best.surf_coef1;
    current.surf_coef2 = best.surf_coef2;

    for l in 0..4 {
        let n_l = nl[l];
        if current.model_orders[l].len() < n_l {
            current.model_orders[l].resize(n_l, 0);
        }
        if current.model_freqs[l].len() < n_l {
            current.model_freqs[l].resize(n_l, 0.0);
        }
        if current.model_freqs_corr[l].len() < n_l {
            current.model_freqs_corr[l].resize(n_l, 0.0);
        }
        if current.model_inertias[l].len() < n_l {
            current.model_inertias[l].resize(n_l, 0.0);
        }
        if best.model_orders[l].len() < n_l
            || best.model_freqs[l].len() < n_l
            || best.model_freqs_corr[l].len() < n_l
            || best.model_inertias[l].len() < n_l
        {
            return Err(StarError::InvalidInput(format!(
                "set_current_from_best: best mode arrays for l={l} shorter than nl={n_l}"
            )));
        }
        for i in 0..n_l {
            current.model_orders[l][i] = best.model_orders[l][i];
            current.model_freqs[l][i] = best.model_freqs[l][i];
            current.model_freqs_corr[l][i] = best.model_freqs_corr[l][i];
            current.model_inertias[l][i] = best.model_inertias[l][i];
        }
    }

    if best.model_r01.len() < ratios_n || best.model_r10.len() < ratios_n {
        return Err(StarError::InvalidInput(format!(
            "set_current_from_best: best ratio r01/r10 arrays shorter than ratios_n={ratios_n}"
        )));
    }
    if current.model_r01.len() < ratios_n {
        current.model_r01.resize(ratios_n, 0.0);
    }
    if current.model_r10.len() < ratios_n {
        current.model_r10.resize(ratios_n, 0.0);
    }
    for i in 0..ratios_n {
        current.model_r01[i] = best.model_r01[i];
        current.model_r10[i] = best.model_r10[i];
    }

    let n_l0 = nl[0];
    if best.model_r02.len() < n_l0 {
        return Err(StarError::InvalidInput(format!(
            "set_current_from_best: best model_r02 shorter than nl(0)={n_l0}"
        )));
    }
    if current.model_r02.len() < n_l0 {
        current.model_r02.resize(n_l0, 0.0);
    }
    for i in 0..n_l0 {
        current.model_r02[i] = best.model_r02[i];
    }
    Ok(())
}

/// Forwards run startup to the user `StarExtras` hook
/// (`astero/private/extras_support.f90:995-1009`).
///
/// Upstream `alloc_extra_info` / `unpack_extra_info` are photo-state helpers
/// marked N/A in `port_status_na/astero.toml`.
///
/// # Errors
/// Propagates any [`StarError`] returned by `extras.extras_startup`.
pub fn astero_extras_startup<E: StarExtras>(
    extras: &mut E,
    model: &mut StarModel,
    restart: bool,
) -> Result<(), StarError> {
    extras.extras_startup(model, restart)
}

/// Returns the number of extra profile columns provided by `extras`
/// (`astero/private/extras_support.f90:1080-1084`).
///
/// # Errors
/// Propagates any [`StarError`] returned by `extras.extra_profile_columns`.
pub fn astero_how_many_extra_profile_columns<E: StarExtras>(
    extras: &E,
    model: &StarModel,
) -> Result<usize, StarError> {
    Ok(extras.extra_profile_columns(model)?.len())
}

/// Returns `(name, zone_values)` pairs for extra profile columns from `extras`
/// (`astero/private/extras_support.f90:1087-1096`).
///
/// # Errors
/// Propagates any [`StarError`] returned by `extras.extra_profile_columns`.
pub fn astero_data_for_extra_profile_columns<E: StarExtras>(
    extras: &E,
    model: &StarModel,
) -> Result<Vec<(String, Vec<f64>)>, StarError> {
    extras.extra_profile_columns(model)
}

#[cfg(test)]
mod tests {
    use spyres_const::{LSUN, MSUN, RSUN, STANDARD_CGRAV};
    use spyres_star::controls::{StarControls, StarJobControls};
    use spyres_star::inlist::runner::DefaultStarExtras;
    use spyres_star::io::report::set_phot_info;
    use spyres_star::state::model::StarModel;

    use super::{
        astero_data_for_extra_profile_columns, astero_extras_startup,
        astero_how_many_extra_profile_columns, set_current_from_best,
    };
    use crate::inlist::controls::AsteroParamSet;
    use crate::search::driver::failed_sample_result;

    #[test]
    fn smoke_extras_support_unwired() {
        let mut model = StarModel::new(
            1,
            Vec::new(),
            StarJobControls::default(),
            StarControls::default(),
        );
        model.mstar = MSUN;
        model.r = vec![RSUN];
        model.m = vec![MSUN];
        model.dm = vec![MSUN];
        model.dm_bar = vec![MSUN];
        model.lum = vec![LSUN];
        model.t = vec![5778.0];
        model.csound = vec![1.0e6];
        model.opacity = vec![1.0];
        model.cgrav = vec![STANDARD_CGRAV];
        model.tau = vec![2.0];
        model.r_center = 0.0;
        model.m_center = 0.0;
        model.l_center = LSUN;
        set_phot_info(&mut model);
        let params = AsteroParamSet {
            initial_mass: 1.0,
            initial_y: 0.28,
            initial_feh: 0.0,
            alpha: 2.0,
            f_ov: 0.0,
            my_param1: 0.0,
            my_param2: 0.0,
            my_param3: 0.0,
        };
        let best = failed_sample_result(&model, params, 1).unwrap();
        let mut current = failed_sample_result(&model, params, 2).unwrap();
        current.chi2 = 12.0;
        set_current_from_best(&mut current, &best, &[0; 4], 0).unwrap();
        assert_eq!(current.chi2, best.chi2);

        let mut extras = DefaultStarExtras;
        astero_extras_startup(&mut extras, &mut model, false).unwrap();
        assert_eq!(
            astero_how_many_extra_profile_columns(&extras, &model).unwrap(),
            0
        );
        assert_eq!(
            astero_data_for_extra_profile_columns(&extras, &model).unwrap(),
            Vec::new()
        );
    }
}
