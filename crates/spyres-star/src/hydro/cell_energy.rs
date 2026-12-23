// SPDX-License-Identifier: GPL-3.0-or-later
//! Cell-specific kinetic and gravitational potential energy in `real(qp)`
//! (`cell_specific_KE_qp`, `cell_start_specific_KE_qp`, `cell_specific_PE_qp`,
//! `cell_start_specific_PE_qp`, and `get_dke_dt_dpe_dt` in
//! `star/private/star_utils.f90:2147-2370`).
//!
//! Upstream evaluates these in `real(qp)` and converts to `real(dp)` at the
//! points noted on each function. [`spyres_math::Quad`] reproduces that
//! arithmetic (`#1279`). Every caller in this crate goes through the
//! kernels here, so the energy equation, the remesh energy bookkeeping and the
//! total-energy diagnostics all see the same values.

use spyres_math::Quad;

use crate::controls::StarError;
use crate::state::model::StarModel;

/// `qhalf = 0.5d0` assigned to a `real(qp)` variable.
#[inline]
fn qhalf() -> Quad {
    Quad::from(0.5_f64)
}

/// `Mbar` (`star_utils.f90:2192-2196`): `mass_correction(k)` converted to
/// `real(qp)` when `use_mass_corrections`, otherwise `1.0_qp`.
#[inline]
fn mbar_qp(model: &StarModel, k: usize) -> Quad {
    if model.controls.use_mass_corrections {
        Quad::from(model.aux.mass_correction[k])
    } else {
        Quad::ONE
    }
}

/// `Mbar` of `cell_start_specific_PE_qp` (`star_utils.f90:2295-2299`):
/// `mass_correction_start(k)` when `use_mass_corrections`, otherwise
/// `1.0_qp`.
///
/// MESA `26.4.1` allocates `mass_correction_start`
/// (`star/private/alloc.f90:641`) and never assigns it. With
/// `zero_when_allocate` the allocation fills it with zeros
/// (`alloc.f90:1460, 1468`); otherwise the value is whatever the
/// allocation left, which has no defined value (#1698).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `use_mass_corrections` is set
/// and `zero_when_allocate` is not.
fn mbar_start_qp(model: &StarModel) -> Result<Quad, StarError> {
    if !model.controls.use_mass_corrections {
        return Ok(Quad::ONE);
    }
    if model.controls.mix_wind.zero_when_allocate {
        return Ok(Quad::ZERO);
    }
    Err(StarError::InvalidInput(String::from(
        "cell_start_specific_PE_qp reads mass_correction_start, which MESA \
         26.4.1 allocates (star/private/alloc.f90:641) and never sets; \
         without zero_when_allocate it has no defined value \
         (star/private/star_utils.f90:2296; #1698)",
    )))
}

/// Result of `specific_pe_qp`.
pub struct CellPe {
    /// `cell_specific_PE_qp` before any conversion to `real(dp)`.
    pub pe: Quad,
    /// `d_dlnR00` (`real(dp)`).
    pub d_dlnr00: f64,
    /// `d_dlnRp1` (`real(dp)`).
    pub d_dlnrp1: f64,
}

/// Arithmetic of `cell_specific_PE_qp` and `cell_start_specific_PE_qp`
/// (`star/private/star_utils.f90:2233-2277,2288-2325`).
///
/// The seven `real(dp)` inputs are converted to `real(qp)` on assignment, as
/// upstream's local variables are. Upstream has no guard on `r00`; a
/// non-positive `r00` gives a non-finite result here, where upstream stops
/// with `mesa_error`.
pub(crate) fn specific_pe_qp(
    mbar: Quad,
    (gp1, mp1, rp1): (f64, f64, f64),
    (g00, m00, r00): (f64, f64, f64),
) -> CellPe {
    // `gravp1 = -Gp1*mp1/rp1`, `d_gravp1_dlnRp1 = -gravp1` (`real(dp)`).
    let (gravp1, d_gravp1_dlnrp1) = if rp1 <= 0.0 {
        (Quad::ZERO, 0.0)
    } else {
        let g = -(Quad::from(gp1) * Quad::from(mp1) / Quad::from(rp1));
        (g, (-g).to_f64())
    };
    // `grav00 = -G00*m00/r00`, `d_grav00_dlnR00 = -grav00` (`real(dp)`).
    let grav00 = -(Quad::from(g00) * Quad::from(m00) / Quad::from(r00));
    let d_grav00_dlnr00 = (-grav00).to_f64();
    // `qhalf*Mbar*(...)` associates as `(qhalf*Mbar)*(...)`.
    let half_mbar = qhalf() * mbar;
    CellPe {
        pe: half_mbar * (gravp1 + grav00),
        d_dlnr00: (half_mbar * Quad::from(d_grav00_dlnr00)).to_f64(),
        d_dlnrp1: (half_mbar * Quad::from(d_gravp1_dlnrp1)).to_f64(),
    }
}

/// Result of `specific_ke_qp`.
pub struct CellKe {
    /// `cell_specific_KE_qp` before any conversion to `real(dp)`.
    pub ke: Quad,
    /// `d_dv00` (`real(dp)`).
    pub d_dv00: f64,
    /// `d_dvp1` (`real(dp)`).
    pub d_dvp1: f64,
}

/// Which velocity variable carries the kinetic energy.
#[derive(Clone, Copy)]
pub(crate) enum KeVelocity {
    /// `u_flag`: cell-centred velocity `u(k)`.
    Cell(f64),
    /// `v_flag`: face velocities `v(k)` and `v(k+1)` (or `v_center`), with
    /// `dv2_dvp1`, which is `v(k+1)` for an interior cell and `0` for the
    /// innermost cell.
    Faces { v0: f64, v1: f64, dv2_dvp1: f64 },
    /// Neither flag: no kinetic energy.
    None,
}

/// Arithmetic of `cell_specific_KE_qp` and `cell_start_specific_KE_qp`
/// (`star/private/star_utils.f90:2147-2173,2184-2221`).
pub(crate) fn specific_ke_qp(mbar: Quad, vel: KeVelocity) -> CellKe {
    let half_mbar = qhalf() * mbar;
    match vel {
        KeVelocity::Cell(u) => {
            // `qhalf*Mbar*v0**2`; `d_dv00 = Mbar*s% u(k)`.
            let v0 = Quad::from(u);
            CellKe {
                ke: half_mbar * (v0 * v0),
                d_dv00: (mbar * v0).to_f64(),
                d_dvp1: 0.0,
            }
        }
        KeVelocity::Faces { v0, v1, dv2_dvp1 } => {
            // `v2 = qhalf*(v0**2 + v1**2)`; `qhalf*Mbar*v2`;
            // `d_dv00 = qhalf*Mbar*dv2_dv00`, `d_dvp1 = qhalf*Mbar*dv2_dvp1`.
            let (q0, q1) = (Quad::from(v0), Quad::from(v1));
            let v2 = qhalf() * (q0 * q0 + q1 * q1);
            CellKe {
                ke: half_mbar * v2,
                d_dv00: (half_mbar * q0).to_f64(),
                d_dvp1: (half_mbar * Quad::from(dv2_dvp1)).to_f64(),
            }
        }
        KeVelocity::None => CellKe {
            ke: Quad::ZERO,
            d_dv00: 0.0,
            d_dvp1: 0.0,
        },
    }
}

/// Inner-face `(G, m_grav, r)` of cell `k` (`star_utils.f90:2244-2252`,
/// `:2302-2310`): the centre values for the innermost cell, the values at
/// face `k+1` otherwise.
fn inner_face(
    model: &StarModel,
    k: usize,
    m_grav: &[f64],
    r: &[f64],
) -> (f64, f64, f64) {
    let nz = model.nz;
    if k + 1 == nz {
        (model.cgrav[nz - 1], model.m_center, model.r_center)
    } else {
        (model.cgrav[k + 1], m_grav[k + 1], r[k + 1])
    }
}

/// `cell_specific_PE_qp` (`star/private/star_utils.f90:2232-2277`) for cell
/// `k` from the model's current `r` and `m_grav`.
///
/// # Panics
/// When the result is NaN or infinite, where upstream stops with
/// `mesa_error(__FILE__,__LINE__,'cell_specific_PE')`
/// (`star_utils.f90:2271-2276`).
#[must_use]
pub fn cell_specific_pe_qp(model: &StarModel, k: usize) -> CellPe {
    let out = specific_pe_qp(
        mbar_qp(model, k),
        inner_face(model, k, &model.m_grav, &model.r),
        (model.cgrav[k], model.m_grav[k], model.r[k]),
    );
    assert!(
        out.pe.is_finite(),
        "mesa_error: cell_specific_PE at k = {} (star/private/star_utils.f90:2275)",
        k + 1
    );
    out
}

/// `cell_specific_KE_qp` (`star/private/star_utils.f90:2184-2221`) for cell
/// `k` from the model's current velocities.
#[must_use]
pub fn cell_specific_ke_qp(model: &StarModel, k: usize) -> CellKe {
    let vel = if model.controls.u_flag {
        KeVelocity::Cell(model.u[k])
    } else if model.controls.v_flag {
        if k + 1 < model.nz {
            KeVelocity::Faces {
                v0: model.v[k],
                v1: model.v[k + 1],
                dv2_dvp1: model.v[k + 1],
            }
        } else {
            KeVelocity::Faces {
                v0: model.v[k],
                v1: model.v_center,
                dv2_dvp1: 0.0,
            }
        }
    } else {
        KeVelocity::None
    };
    specific_ke_qp(mbar_qp(model, k), vel)
}

/// `cell_start_specific_KE_qp` (`star/private/star_utils.f90:2147-2173`):
/// the start-of-step `<v**2>` kinetic energy of cell `k`, with
/// `mass_correction(k)` (not its start value) as `Mbar`.
#[must_use]
pub fn cell_start_specific_ke_qp(model: &StarModel, k: usize) -> Quad {
    let vel = if model.controls.u_flag {
        KeVelocity::Cell(model.u_start[k])
    } else if model.controls.v_flag {
        let v1 = if k + 1 < model.nz {
            model.v_start[k + 1]
        } else {
            model.v_center
        };
        KeVelocity::Faces {
            v0: model.v_start[k],
            v1,
            dv2_dvp1: 0.0,
        }
    } else {
        KeVelocity::None
    };
    specific_ke_qp(mbar_qp(model, k), vel).ke
}

/// `cell_start_specific_KE` (`star/private/star_utils.f90:2140-2144`): the
/// `real(qp)` value converted to `real(dp)`.
#[must_use]
pub fn cell_start_specific_ke(model: &StarModel, k: usize) -> f64 {
    cell_start_specific_ke_qp(model, k).to_f64()
}

/// `cell_start_specific_PE_qp` (`star/private/star_utils.f90:2287-2325`), a
/// `real(dp)` function with `real(qp)` locals: the start-of-step potential
/// energy of cell `k` from `r_start`, `m_grav_start` and
/// `mass_correction_start`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `use_mass_corrections` makes it
/// read the never-set `mass_correction_start` (see `mbar_start_qp`).
///
/// # Panics
/// When the result is NaN or infinite, where upstream stops with
/// `mesa_error` (`star_utils.f90:2319-2324`).
pub fn cell_start_specific_pe_qp(
    model: &StarModel,
    k: usize,
) -> Result<f64, StarError> {
    let mbar = mbar_start_qp(model)?;
    let pe = specific_pe_qp(
        mbar,
        inner_face(model, k, &model.aux.m_grav_start, &model.aux.r_start),
        (
            model.cgrav[k],
            model.aux.m_grav_start[k],
            model.aux.r_start[k],
        ),
    )
    .pe
    .to_f64();
    assert!(
        pe.is_finite(),
        "mesa_error: cell_start_specific_PE_qp at k = {} (star/private/star_utils.f90:2323)",
        k + 1
    );
    Ok(pe)
}

/// `cell_start_specific_PE` (`star/private/star_utils.f90:2280-2284`).
///
/// # Errors
/// As [`cell_start_specific_pe_qp`].
pub fn cell_start_specific_pe(
    model: &StarModel,
    k: usize,
) -> Result<f64, StarError> {
    cell_start_specific_pe_qp(model, k)
}

/// `cell_specific_PE` (`star/private/star_utils.f90:2224-2229`): the
/// `real(qp)` value converted to `real(dp)`. [`cell_specific_pe_partials`]
/// also returns the `d_dlnR00` and `d_dlnRp1` outputs.
///
/// # Panics
/// As [`cell_specific_pe_qp`].
#[must_use]
pub fn cell_specific_pe(model: &StarModel, k: usize) -> f64 {
    cell_specific_pe_qp(model, k).pe.to_f64()
}

/// `cell_specific_PE(s,k,d_dlnR00,d_dlnRp1)`
/// (`star/private/star_utils.f90:2224-2229`): `(PE, d_dlnR00, d_dlnRp1)` in
/// $\mathrm{erg\,g^{-1}}$.
///
/// # Panics
/// As [`cell_specific_pe_qp`].
#[must_use]
pub fn cell_specific_pe_partials(
    model: &StarModel,
    k: usize,
) -> (f64, f64, f64) {
    let out = cell_specific_pe_qp(model, k);
    (out.pe.to_f64(), out.d_dlnr00, out.d_dlnrp1)
}

/// `cell_specific_KE` (`star/private/star_utils.f90:2176-2181`): the
/// `real(qp)` value converted to `real(dp)`. [`cell_specific_ke_partials`]
/// also returns the `d_dv00` and `d_dvp1` outputs.
#[must_use]
pub fn cell_specific_ke(model: &StarModel, k: usize) -> f64 {
    cell_specific_ke_qp(model, k).ke.to_f64()
}

/// `cell_specific_KE(s,k,d_dv00,d_dvp1)`
/// (`star/private/star_utils.f90:2176-2181`): `(KE, d_dv00, d_dvp1)`.
#[must_use]
pub fn cell_specific_ke_partials(
    model: &StarModel,
    k: usize,
) -> (f64, f64, f64) {
    let out = cell_specific_ke_qp(model, k);
    (out.ke.to_f64(), out.d_dv00, out.d_dvp1)
}

/// `cell_specific_rotational_energy` (`star/private/star_utils.f90:2328-2339`):
/// face average `0.5 * (e_p1 + e_00)` with `e = i_rot%val * omega * omega` in
/// $\mathrm{erg\,g^{-1}}$.
///
/// Reproduces MESA `26.4.1` verbatim, including the absence of an extra `0.5`
/// factor inside `e_00` and `e_p1`.
#[must_use]
pub fn cell_specific_rotational_energy(model: &StarModel, k: usize) -> f64 {
    let e_00 = model.aux.i_rot[k] * model.omega[k] * model.omega[k];
    let e_p1 = if k + 1 < model.nz {
        model.aux.i_rot[k + 1] * model.omega[k + 1] * model.omega[k + 1]
    } else {
        0.0
    };
    0.5 * (e_p1 + e_00)
}

/// Returns the `RSP2` cell specific turbulent energy $w_k^2$ in
/// $\mathrm{erg\,g^{-1}}$ (`pow2(s% w(k))` in `star/private/star_utils.f90:2408, 2491`).
#[must_use]
pub fn cell_rsp2_eturb(model: &StarModel, k: usize) -> f64 {
    if model.layout.i_w.is_some() {
        // `get_etrb = pow2(s% w(k))`
        // (`star/private/auto_diff_support.f90:390-394`).
        model.aux.rsp.w.get(k).map_or(0.0, |&w| spyres_math::pow2(w))
    } else {
        model.aux.etrb.get(k).copied().unwrap_or(0.0)
    }
}

/// `cell_specific_total_energy` (`star/private/star_utils.f90:2397-2410`):
/// specific total energy of cell `k` in $\mathrm{erg\,g^{-1}}$, summing
/// internal, radial kinetic (when `v_flag || u_flag`), gravitational potential,
/// rotational (when `rotation_flag && include_rotation_in_total_energy`),
/// `RSP2` (`w^2`), and `RSP` (`RSP_Et`) contributions in upstream order.
///
/// # Panics
/// As [`cell_specific_pe_qp`].
#[must_use]
pub fn cell_specific_total_energy(model: &StarModel, k: usize) -> f64 {
    let mut cell_total = model.energy[k];
    if model.controls.v_flag || model.controls.u_flag {
        cell_total += cell_specific_ke(model, k);
    }
    cell_total += cell_specific_pe(model, k);
    if model.controls.rotation_flag
        && model.controls.include_rotation_in_total_energy
    {
        cell_total += cell_specific_rotational_energy(model, k);
    }
    if model.controls.rsp2_flag {
        cell_total += cell_rsp2_eturb(model, k);
    }
    if model.controls.rsp_flag {
        cell_total += model.aux.rsp.et_rsp[k];
    }
    cell_total
}

/// Output of [`get_dke_dt_dpe_dt`], all `real(dp)`.
#[derive(Clone, Copy, Debug)]
pub struct DkeDpeDt {
    /// Rate of change of specific kinetic energy
    /// ($\mathrm{erg\,g^{-1}\,s^{-1}}$).
    pub dke_dt: f64,
    /// Partial of `dke_dt` with respect to `v(k)` or `u(k)`.
    pub d_dkedt_dv00: f64,
    /// Partial of `dke_dt` with respect to `v(k+1)`.
    pub d_dkedt_dvp1: f64,
    /// Rate of change of specific potential energy
    /// ($\mathrm{erg\,g^{-1}\,s^{-1}}$).
    pub dpe_dt: f64,
    /// Partial of `dpe_dt` with respect to `lnR(k)`.
    pub d_dpedt_dlnr00: f64,
    /// Partial of `dpe_dt` with respect to `lnR(k+1)`.
    pub d_dpedt_dlnrp1: f64,
}

/// `get_dke_dt_dpe_dt` (`star/private/star_utils.f90:2342-2370`).
///
/// `PE_start`, `PE_new`, `KE_start` and `KE_new` are `real(dp)` upstream, so
/// each `real(qp)` energy is converted to `f64` before the difference is
/// taken, and the difference and the division by `dt` are in `f64`.
///
/// # Errors
/// As [`cell_start_specific_pe_qp`].
pub fn get_dke_dt_dpe_dt(
    model: &StarModel,
    k: usize,
    dt: f64,
) -> Result<DkeDpeDt, StarError> {
    // Rate of change in specific PE (`star_utils.f90:2357-2363`).
    let pe_start = cell_start_specific_pe_qp(model, k)?;
    let pe_new_qp = cell_specific_pe_qp(model, k);
    let pe_new = pe_new_qp.pe.to_f64();
    let q1 = pe_new - pe_start;
    let dpe_dt = q1 / dt;
    let d_dpedt_dlnr00 = pe_new_qp.d_dlnr00 / dt;
    let d_dpedt_dlnrp1 = pe_new_qp.d_dlnrp1 / dt;
    // Rate of change in specific KE (`star_utils.f90:2364-2369`).
    let ke_start = cell_start_specific_ke_qp(model, k).to_f64();
    let ke_new_qp = cell_specific_ke_qp(model, k);
    let ke_new = ke_new_qp.ke.to_f64();
    let q1 = ke_new - ke_start;
    let dke_dt = q1 / dt;
    Ok(DkeDpeDt {
        dke_dt,
        d_dkedt_dv00: ke_new_qp.d_dv00 / dt,
        d_dkedt_dvp1: ke_new_qp.d_dvp1 / dt,
        dpe_dt,
        d_dpedt_dlnr00,
        d_dpedt_dlnrp1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};

    #[test]
    fn cell_start_specific_ke_and_pe_match_qp_helpers() {
        let mut m = StarModel::new(
            2,
            vec![1],
            StarJobControls::default(),
            StarControls {
                v_flag: true,
                ..StarControls::default()
            },
        );
        m.dm = vec![1.0e32, 2.0e32];
        m.m = vec![3.0e32, 2.0e32];
        m.m_grav = vec![3.0e32, 2.0e32];
        m.r = vec![2.0e10, 1.0e10];
        m.cgrav = vec![6.6743e-8; 2];
        m.v = vec![1.0e6, 5.0e5];
        m.aux.m_grav_start = m.m_grav.clone();
        m.aux.r_start = m.r.clone();
        m.v_start = m.v.clone();

        let ke0 = cell_start_specific_ke(&m, 0);
        let ke1 = cell_start_specific_ke(&m, 1);
        assert_eq!(ke0.to_bits(), cell_start_specific_ke_qp(&m, 0).to_f64().to_bits());
        assert_eq!(ke1.to_bits(), cell_start_specific_ke_qp(&m, 1).to_f64().to_bits());
        assert!(ke0 > 0.0 && ke1 > 0.0);

        let pe0 = cell_start_specific_pe(&m, 0).expect("pe0");
        assert_eq!(
            pe0.to_bits(),
            cell_start_specific_pe_qp(&m, 0).expect("pe0 qp").to_bits()
        );
        assert!(pe0 < 0.0);
    }
}
