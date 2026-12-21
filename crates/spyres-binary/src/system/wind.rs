// SPDX-License-Identifier: GPL-3.0-or-later
//! Intrinsic stellar wind evaluation and eccentric wind enhancement
//! adapter (`binary/private/binary_wind.f90:33-170`).

use std::cell::RefCell;

use spyres_star::inlist::runner::StarExtras;
use spyres_star::winds::winds::do_set_mdot_with_extras;
use spyres_star::{StarError, StarModel};

use crate::physics::edd_wind::eval_tout_wind_enhancement_orbit_averaged;
use crate::step::extras::BinaryExtras;
use crate::system::jdot::star_photosphere_radius_cm;

pub(crate) struct StarWindExtrasAdapter<'a> {
    pub(crate) extras: RefCell<&'a mut dyn BinaryExtras>,
    pub(crate) star_idx: usize,
    pub(crate) ignore_rlof: bool,
}

impl StarExtras for StarWindExtrasAdapter<'_> {
    fn other_wind(
        &self,
        model: &StarModel,
        l: f64,
        ms: f64,
        r: f64,
        t: f64,
    ) -> Result<Option<f64>, StarError> {
        let opt = self.extras.borrow_mut().other_wind_msun_yr_with_surface(
            model,
            self.star_idx,
            self.ignore_rlof,
            l,
            ms,
            r,
            t,
        )?;
        // The hook returns upstream's `-w` in Msun/yr; `set_mdot` applies
        // `wind*Msun/secyer` once (`star/private/winds.f90:186-189`), so a
        // g/s round trip here would change the last bit. Upstream does not
        // clamp `w`: a negative value only fails the `wind*Msun/secyer >
        // abs(wind_mdot)` test (`winds.f90:186`) or enters the hot/cool blend
        // (`:172-184`) as it is.
        Ok(opt.map(|w| -w))
    }
}

/// Evaluates intrinsic stellar wind $\dot{M}_{\mathrm{wind}} \le 0$ ($\mathrm{g\,s^{-1}}$)
/// with orbit-averaged Tout & Eggleton (1988) tidal wind enhancement over
/// `(eccentricity, anomaly_steps)` (`Tout_enhance_wind`,
/// `binary/private/binary_wind.f90:121-153`).
#[allow(clippy::too_many_arguments)]
pub fn eval_star_intrinsic_wind_cgs_eccentric(
    star: &mut StarModel,
    star_idx: usize,
    rl_cm: f64,
    do_enhance: bool,
    b_wind: f64,
    eccentricity: f64,
    anomaly_steps: usize,
    ignore_rlof: bool,
    extras: &mut dyn BinaryExtras,
) -> Result<f64, StarError> {
    eval_star_intrinsic_wind_cgs_eccentric_with_b_r(
        star,
        star_idx,
        rl_cm,
        None,
        do_enhance,
        b_wind,
        eccentricity,
        anomaly_steps,
        ignore_rlof,
        extras,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_star_intrinsic_wind_cgs_eccentric_with_b_r(
    star: &mut StarModel,
    star_idx: usize,
    rl_cm: f64,
    b_r_cm: Option<f64>,
    do_enhance: bool,
    b_wind: f64,
    eccentricity: f64,
    anomaly_steps: usize,
    ignore_rlof: bool,
    extras: &mut dyn BinaryExtras,
) -> Result<f64, StarError> {
    let (saved_mc, saved_other_adj) = star.with_internal_controls_diff(
        "binary_wind:eval_star_intrinsic_wind:enter",
        "binary/private/binary_wind.f90:155",
        |c| {
            (
                std::mem::replace(&mut c.mass_change, 0.0),
                std::mem::replace(&mut c.use_other_adjust_mdot, false),
            )
        },
    );
    let saved_mdot = star.mstar_dot;
    let saved_rot_boost = star.aux.step_hist.rotational_mdot_boost_old;
    let saved_sedd = star.aux.step_hist.super_eddington_wind_mdot;
    let saved_rlo = star.aux.step_hist.doing_rlo_wind;
    let saved_explicit = star.aux.step_hist.explicit_mstar_dot;

    let adapter = StarWindExtrasAdapter {
        extras: RefCell::new(extras),
        star_idx,
        ignore_rlof,
    };
    let res = do_set_mdot_with_extras(star, &adapter);
    let mut wind_cgs = star.mstar_dot;

    star.with_internal_controls_diff(
        "binary_wind:eval_star_intrinsic_wind:restore",
        "binary/private/binary_wind.f90:155",
        |c| {
            c.mass_change = saved_mc;
            c.use_other_adjust_mdot = saved_other_adj;
        },
    );
    star.mstar_dot = saved_mdot;
    star.aux.step_hist.rotational_mdot_boost_old = saved_rot_boost;
    star.aux.step_hist.super_eddington_wind_mdot = saved_sedd;
    star.aux.step_hist.doing_rlo_wind = saved_rlo;
    star.aux.step_hist.explicit_mstar_dot = saved_explicit;
    res?;

    if do_enhance {
        // `binary/private/binary_wind.f90:155` reads stored `b% r(s_i)` when
        // called from `adjust_mdots`; standalone helpers fall back to star cache.
        let r_phot_cm = match b_r_cm {
            Some(r) => r,
            None => star_photosphere_radius_cm(star)?,
        };
        wind_cgs = eval_tout_wind_enhancement_orbit_averaged(
            wind_cgs,
            r_phot_cm,
            rl_cm,
            b_wind,
            eccentricity,
            anomaly_steps,
        );
    }
    Ok(wind_cgs)
}
