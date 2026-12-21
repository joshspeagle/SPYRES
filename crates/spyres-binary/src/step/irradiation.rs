// SPDX-License-Identifier: GPL-3.0-or-later
//! Binary companion irradiation heating (`binary/private/binary_irradiation.f90:33-60`,
//! `star/private/star_utils.f90:1849-1866`).

use spyres_autodiff::f_min_mesa;
use spyres_const::{LSUN, PI};
use spyres_star::{cached_photosphere_info, StarError, StarModel};

use crate::system::system::{BinaryCompanion, BinarySystem};

/// Evaluates `eval_irradiation_heat` (`star/private/star_utils.f90:1849-1866`)
/// on `star`'s current mesh (`irradiation_dq = 4 * pi * r(1)^2 * sigma / xmstar`
/// with partial-cell weighting on the straddling cell).
pub(crate) fn refresh_star_irradiation_heat(star: &mut StarModel) {
    let nz = star.nz;
    if star.aux.irradiation_heat.len() != nz {
        star.aux.irradiation_heat.resize(nz, 0.0);
    }
    let f_irr = star.controls.irradiation_flux;
    let sigma_max = star.controls.column_depth_for_irradiation;
    if f_irr == 0.0 || sigma_max <= 0.0 || nz == 0 || star.mstar <= 0.0 {
        star.aux.irradiation_heat.fill(0.0);
        return;
    }
    let r0 = star.r[0];
    let xmstar = star.mstar - star.m_center;
    let irradiation_dq = (4.0 * PI) * r0 * r0 * sigma_max / xmstar;
    let eps = 0.25 * f_irr / sigma_max;
    for k in 0..nz {
        let xq = 1.0 - star.q[k];
        let dq_k = star.dq[k];
        star.aux.irradiation_heat[k] = if irradiation_dq > xq {
            if irradiation_dq < xq + dq_k && dq_k > 0.0 {
                eps * (irradiation_dq - xq) / dq_k
            } else {
                eps
            }
        } else {
            0.0
        };
    }
}

impl BinarySystem {
    /// Evaluates `adjust_irradiation` (`binary/private/binary_irradiation.f90:33-60`).
    ///
    /// # Errors
    /// Returns [`StarError`] if `use_accretor_luminosity_for_irrad` is set and
    /// the stellar accretor's `photosphere` cache is empty.
    pub fn adjust_irradiation(&mut self) -> Result<(), StarError> {
        let col_depth = self.controls.col_depth_for_eps_extra;
        if col_depth <= 0.0 {
            return Ok(());
        }
        let f_irr = if self.controls.accretion_powered_irradiation {
            let lx = self.last_mdot.accretion_luminosity;
            // `binary/private/binary_irradiation.f90:44`:
            // `4*pi*pow2(b% separation)`, `binary_irradiation.o:0x9c`
            // (`minsd 0x8(%rsp), %xmm1`): flux in `%xmm1` (DST), `max_F_irr` in SRC.
            f_min_mesa(
                lx / (4.0 * PI * spyres_math::pow2(self.separation)),
                self.controls.max_f_irr,
            )
        } else if self.controls.use_accretor_luminosity_for_irrad {
            let Some(s_acc) = (match &self.companion {
                BinaryCompanion::Star(s2) => Some(&**s2),
                BinaryCompanion::PointMass { .. } => None,
            }) else {
                return Ok(());
            };
            // `binary/private/binary_irradiation.f90:51` reads cached
            // `(b% s_accretor% L_phot)*Lsun`.
            let lx = cached_photosphere_info(s_acc)?.l_lsun * LSUN;
            // `binary/private/binary_irradiation.f90:52`:
            // `4*pi*pow2(b% separation)`, `binary_irradiation.o:0xff`
            // (`minsd 0x8(%rsp), %xmm1`): flux in `%xmm1` (DST), `max_F_irr` in SRC.
            f_min_mesa(
                lx / (4.0 * PI * spyres_math::pow2(self.separation)),
                self.controls.max_f_irr,
            )
        } else {
            if self.controls.irrad_flux_at_std_distance <= 0.0 {
                return Ok(());
            }
            let ratio =
                self.controls.std_distance_for_irradiation / self.separation;
            self.controls.irrad_flux_at_std_distance * (ratio * ratio)
        };
        self.donor.with_internal_controls_diff(
            "binary_irradiation:apply_irradiation",
            "binary/private/binary_irradiation.f90:33-60",
            |c| {
                c.irradiation_flux = f_irr;
                c.column_depth_for_irradiation = col_depth;
            },
        );
        refresh_star_irradiation_heat(&mut self.donor);
        Ok(())
    }
}
