// SPDX-License-Identifier: GPL-3.0-or-later
//! Cycle period and amplitude detection (`gather_pulse_statistics`,
//! `check_cycle_completed`) and $P\,\mathrm{d}V$ work integrals
//! (`star/private/rsp.f90:574-1028`).

use std::path::Path;

use crate::controls::StarError;
use crate::rsp::def::RspDerivedConsts;
use crate::rsp::lina_io::{
    write_gfortran_ed, write_gfortran_f, write_gfortran_i,
};
use crate::state::model::StarModel;

/// Updates surface luminosity extrema and cycle statistics at the end of a
/// nonlinear `RSP` step (`gather_pulse_statistics` in `star/private/rsp.f90:765-795`).
///
/// # Errors
/// Propagates the `mesa_error` of [`check_cycle_completed`].
pub fn gather_pulse_statistics(
    model: &mut StarModel,
    dc: &RspDerivedConsts,
) -> Result<(), StarError> {
    let l_sun_ratio = model.lum[0] / dc.sunl;
    if l_sun_ratio > model.aux.rsp.lmax {
        model.aux.rsp.lmax = l_sun_ratio;
    }
    if l_sun_ratio < model.aux.rsp.lmin {
        model.aux.rsp.lmin = l_sun_ratio;
    }
    model.aux.rsp.inside = 0;
    let cycle_complete = check_cycle_completed(model, dc)?;
    model.aux.rsp.ull = model.aux.rsp.un;
    model.aux.rsp.te_start = model.aux.rsp.time_sec;
    if cycle_complete {
        let rsp = &mut model.aux.rsp;
        if rsp.num_periods > 1 {
            rsp.grekm =
                (rsp.ekmax - rsp.ekmaxl) / (rsp.ekmax + rsp.ekmaxl) * 2.0;
            let f_new = model.controls.rsp.grekm_avg_abs_frac_new;
            rsp.grekm_avg_abs =
                f_new * rsp.grekm.abs() + (1.0 - f_new) * rsp.grekm_avg_abs;
        }
        rsp.ekdel = rsp.ekmax - rsp.ekmin;
        rsp.ekmaxl = rsp.ekmax;
        rsp.ekmax = -10.0e50;
        rsp.ekmin = 10.0e50;
        rsp.delta_r = rsp.rmax - rsp.rmin;
        rsp.rmax = -dc.sunr;
        rsp.rmin = dc.sunr;
        // `star/private/rsp.f90:790` (no guard on `LMAX/LMIN`).
        rsp.delta_mag = 2.5 * spyres_math::log10(rsp.lmax / rsp.lmin);
        rsp.lmin = 10.0e10;
        rsp.lmax = -10.0e10;
        rsp.vmax = 0.0;
    }
    Ok(())
}

/// Detects downward $v_1 = 0$ photospheric cycle crossings
/// (`check_cycle_completed` in `star/private/rsp.f90:963-1028`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when the new period is NaN or
/// infinite (`mesa_error` at `star/private/rsp.f90:994-1000`).
pub fn check_cycle_completed(
    model: &mut StarModel,
    dc: &RspDerivedConsts,
) -> Result<bool, StarError> {
    let tet = model.aux.rsp.time_sec;
    let un = model.v[0];
    model.aux.rsp.un = un;
    if model.model_number == 1 {
        return Ok(false);
    }
    let ull = model.aux.rsp.ull;
    if un > 0.0 && ull <= 0.0 {
        model.aux.rsp.rmin = model.r[0] / dc.sunr;
    }
    if !model.aux.rsp.have_set_velocities {
        return Ok(false);
    }
    let r_surf_sun = model.r[0] / dc.sunr;
    if r_surf_sun < model.controls.rsp.min_max_r_for_periods {
        return Ok(false);
    }
    let mach_surf = un / model.csound[0];
    if mach_surf > model.aux.rsp.vmax {
        model.aux.rsp.vmax = mach_surf;
    }
    if un * ull > 0.0 || un > 0.0 {
        return Ok(false);
    }
    let mut t0 = tet;
    let min_period =
        model.aux.rsp.period_lin * model.controls.rsp.min_period_div_periodlin;
    if (un - ull).abs() > 1.0e-10 {
        let te_st = model.aux.rsp.te_start;
        t0 = te_st - (te_st - tet) * ull / (ull - un);
    }
    // `T0` is a module variable (`star/private/rsp.f90:987-989`).
    model.aux.rsp.t0 = t0;
    if min_period > 0.0 && t0 - model.aux.rsp.tt1 < min_period {
        return Ok(false);
    }
    if r_surf_sun - model.aux.rsp.rmin
        < model.controls.rsp.min_deltar_for_periods
    {
        return Ok(false);
    }
    if model.aux.rsp.first == 1 {
        model.aux.rsp.num_periods += 1;
        model.aux.rsp.period = t0 - model.aux.rsp.tt1;
        // `star/private/rsp.f90:994-1000`: `is_bad(s% rsp_period)` -> `mesa_error`.
        if !model.aux.rsp.period.is_finite() {
            return Err(StarError::InvalidInput(format!(
                "check_cycle_completed: bad PERIOD {} at model {} (TET={tet}, T0={t0}, TT1={})",
                model.aux.rsp.period,
                model.model_number,
                model.aux.rsp.tt1
            )));
        }
        model.aux.rsp.rmax = r_surf_sun;
        write_cycle_report(model, tet)?;
        // `rsp.f90:1015-1017`.
        model.aux.rsp.prev_period_counts = [
            count_i32(model.num_retries),
            count_i32(model.model_number),
            count_i32(model.total_num_solver_iterations),
        ];
        model.aux.rsp.tt1 = t0;
        model.aux.rsp.inside = 1;
        model.aux.rsp.vmax = 0.0;
        Ok(true)
    } else {
        model.aux.rsp.tt1 = t0;
        model.aux.rsp.first = 1;
        model.aux.rsp.id_step = 0;
        Ok(false)
    }
}

/// A step counter as the Fortran default integer upstream keeps it.
fn count_i32(n: usize) -> i32 {
    i32::try_from(n).unwrap_or(i32::MAX)
}

/// The cycle line `check_cycle_completed` writes when a period completes
/// (`star/private/rsp.f90:1003-1014`): period number and length in days,
/// `RMAX - RMIN` in solar radii, the cycle's peak `v/cs`, and the retries,
/// steps and solver iterations per step since the previous cycle, from the
/// counts of [`crate::rsp::def::RspState::prev_period_counts`].
///
/// # Errors
/// [`StarError::InvalidInput`] if the record cannot be formatted.
fn write_cycle_report(model: &StarModel, time: f64) -> Result<(), StarError> {
    use spyres_utils::fortran_format::{FortranFormat, FortranValue as V};
    let rsp = &model.aux.rsp;
    let [prev_retries, prev_steps, prev_iters] = rsp.prev_period_counts;
    let model_number = i64::from(count_i32(model.model_number));
    let steps = model_number - i64::from(prev_steps);
    let iters = i64::from(count_i32(model.total_num_solver_iterations))
        - i64::from(prev_iters);
    let fmt = FortranFormat::parse(
        "(a7,i7,f11.5,a9,f11.5,a14,f9.5,a9,i3,a7,i6,a16,f9.5,a6,i10,a6,f10.3)",
    )
    .map_err(StarError::InvalidInput)?;
    let records = fmt
        .write_statement(&[
            V::Str("period"),
            V::Int(rsp.num_periods as i64),
            V::Real(rsp.period / (24.0 * 3600.0)),
            V::Str("delta R"),
            V::Real(rsp.rmax - rsp.rmin),
            V::Str("max vsurf/cs"),
            V::Real(rsp.vmax),
            V::Str("retries"),
            V::Int(
                i64::from(count_i32(model.num_retries))
                    - i64::from(prev_retries),
            ),
            V::Str("steps"),
            V::Int(steps),
            V::Str("iters/step"),
            V::Real(iters as f64 / steps as f64),
            V::Str("model"),
            V::Int(model_number),
            V::Str("days"),
            V::Real(time / (24.0 * 3600.0)),
        ])
        .map_err(StarError::InvalidInput)?;
    for r in records {
        println!("{r}");
    }
    Ok(())
}

/// Computes the running cycle $P\,\mathrm{d}V$ growth rate `grpdv`
/// (`get_GRPDV` in `star/private/rsp.f90:798-815`).
pub fn get_grpdv(model: &mut StarModel, dc: &RspDerivedConsts) {
    let nzn = model.nz;
    let dt = model.dt;
    let mut pdvwork = 0.0_f64;
    for i in 1..=nzn {
        let k0 = nzn - i;
        let idx = i - 1;
        let dm = model.dm[k0];
        let rsp = &mut model.aux.rsp;
        let dv = rsp.vv0[idx] - rsp.vol_rsp[k0];
        // Left-associative `(WORK(I) + dVol*dm*(...)) - dt*dm*Eq(k)`
        // (`star/private/rsp.f90:804-807`); Rust `+= a - b` would group
        // `WORK(I) + (a - b)`.
        rsp.work[idx] = (rsp.work[idx]
            + dv * dm
                * (dc.theta * (rsp.ppp0[idx] + rsp.ppq0[idx])
                    + dc.theta1
                        * ((model.pgas[k0] + model.prad[k0])
                            + rsp.pvsc_rsp[k0])))
            - dt * dm * rsp.eq_rsp[k0];
        rsp.workq[idx] +=
            dv * dm * (dc.theta * rsp.ppq0[idx] + dc.theta1 * rsp.pvsc_rsp[k0]);
        pdvwork += rsp.work[idx];
    }
    model.aux.rsp.pdvwork = pdvwork;
    let grpdv = pdvwork / model.aux.rsp.ekdel;
    model.aux.rsp.grpdv = if grpdv.is_finite() { grpdv } else { 0.0 };
}

/// Accumulates and resets cycle $P\,\mathrm{d}V$ work integrals and optionally
/// writes the `work` output file (`calculate_work_integrals` in
/// `star/private/rsp.f90:860-941`).
///
/// # Errors
/// Returns [`StarError::IoError`] if writing `work_filename` fails.
pub fn calculate_work_integrals(
    model: &mut StarModel,
    dc: &RspDerivedConsts,
    log_dir: Option<&Path>,
) -> Result<(), StarError> {
    let nzn = model.nz;
    let dt = model.dt;
    if model.aux.rsp.inside == 1 && model.aux.rsp.iwork == 1 {
        model.aux.rsp.iwork = 0;
        for i in 1..=nzn {
            let k0 = nzn - i;
            let idx = i - 1;
            let dm = model.dm[k0];
            let rsp = &mut model.aux.rsp;
            let dvol = rsp.vv0[idx] - rsp.vol_start[k0];
            let p_tw = dc.theta * rsp.ppp0[idx]
                + dc.theta1 * (rsp.pgas_start[k0] + rsp.prad_start[k0]);
            let pvsc_tw =
                dc.theta * rsp.ppq0[idx] + dc.theta1 * rsp.pvsc_start[k0];
            let ptrb_tw =
                dc.thetat * rsp.ppt0[idx] + dc.thetat1 * rsp.ptrb_start[k0];
            // Left-associative `(WORK(I) + dVol*dm*(P_tw + Pvsc_tw + Ptrb_tw))
            // - dt*dm*Eq(k)` (`star/private/rsp.f90:877-879`,
            // `star/make/rsp.o:0x1715-0x171e`); Rust `+= a - b` would group
            // `WORK(I) + (a - b)`.
            rsp.work[idx] = (rsp.work[idx]
                + dvol * dm * (p_tw + pvsc_tw + ptrb_tw))
                - dt * dm * rsp.eq_rsp[k0];
            rsp.workq[idx] += dvol * dm * pvsc_tw;
            rsp.workt[idx] += dvol * dm * ptrb_tw;
            rsp.workc[idx] -= dt * dm * rsp.eq_rsp[k0];
        }
        // `star/private/rsp.f90:885-897`: written whenever
        // `rsp_num_periods == RSP_work_period`, with no other condition.
        if (model.aux.rsp.num_periods as isize)
            == model.controls.rsp.work_period
        {
            if let Some(dir) = log_dir {
                let mut buf = String::new();
                let ekd = model.aux.rsp.ekdel;
                for i in 1..=nzn {
                    let k0 = nzn - i;
                    let idx = i - 1;
                    let dm_ext: f64 = model.dm[..=k0].iter().sum();
                    let rsp = &model.aux.rsp;
                    // `'(I3,tr1,F7.4,4(tr1,d16.10))'` (`star/private/rsp.f90:891-894`).
                    write_gfortran_i(&mut buf, i, 3);
                    buf.push(' ');
                    write_gfortran_f(
                        &mut buf,
                        spyres_math::log10(dm_ext),
                        7,
                        4,
                    );
                    for v in [
                        rsp.work[idx] / ekd,
                        rsp.workq[idx] / ekd,
                        rsp.workt[idx] / ekd,
                        rsp.workc[idx] / ekd,
                    ] {
                        buf.push(' ');
                        write_gfortran_ed(&mut buf, v, 16, 10, 'D');
                    }
                    buf.push('\n');
                }
                let work_path =
                    dir.join(model.controls.rsp.work_filename.trim());
                std::fs::write(&work_path, buf).map_err(|e| {
                    StarError::IoError(format!(
                        "failed to write RSP work file '{}': {e}",
                        work_path.display()
                    ))
                })?;
            }
        }
        let mut pdvwork = 0.0_f64;
        for idx in 0..nzn {
            pdvwork += model.aux.rsp.work[idx];
            model.aux.rsp.work[idx] = 0.0;
            model.aux.rsp.workq[idx] = 0.0;
            model.aux.rsp.workt[idx] = 0.0;
            model.aux.rsp.workc[idx] = 0.0;
        }
        model.aux.rsp.pdvwork = pdvwork;
        // `star/private/rsp.f90:907` has no `is_bad` reset (unlike `get_GRPDV`).
        model.aux.rsp.grpdv = pdvwork / model.aux.rsp.ekdel;
    }

    if (model.aux.rsp.num_periods == 0 || model.aux.rsp.inside == 1)
        && model.aux.rsp.iwork == 0
    {
        model.aux.rsp.iwork = 1;
        for i in 1..=nzn {
            let k0 = nzn - i;
            let idx = i - 1;
            let rsp = &mut model.aux.rsp;
            rsp.vv0[idx] = rsp.vol_start[k0];
            rsp.ppp0[idx] = rsp.pgas_start[k0] + rsp.prad_start[k0];
            rsp.ppq0[idx] = rsp.pvsc_start[k0];
            rsp.ppt0[idx] = rsp.ptrb_start[k0];
            rsp.ppc0[idx] = rsp.chi_start[k0];
        }
    }

    if model.aux.rsp.iwork == 1 {
        for i in 1..=nzn {
            let k0 = nzn - i;
            let idx = i - 1;
            let dm = model.dm[k0];
            let rsp = &mut model.aux.rsp;
            let dvol = rsp.vol_rsp[k0] - rsp.vol_start[k0];
            let p_tw = dc.theta * (model.pgas[k0] + model.prad[k0])
                + dc.theta1 * (rsp.pgas_start[k0] + rsp.prad_start[k0]);
            let pvsc_tw =
                dc.theta * rsp.pvsc_rsp[k0] + dc.theta1 * rsp.pvsc_start[k0];
            let ptrb_tw =
                dc.thetat * rsp.ptrb_rsp[k0] + dc.thetat1 * rsp.ptrb_start[k0];
            rsp.work[idx] +=
                dm * (dvol * (p_tw + pvsc_tw + ptrb_tw) - dt * rsp.eq_rsp[k0]);
            rsp.workq[idx] += dm * dvol * pvsc_tw;
            rsp.workt[idx] += dm * dvol * ptrb_tw;
            rsp.workc[idx] -= dt * dm * rsp.eq_rsp[k0];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::check_cycle_completed;
    use crate::controls::{StarControls, StarJobControls};
    use crate::rsp::def::RspDerivedConsts;
    use crate::state::model::StarModel;

    /// `star/private/rsp.f90:994-1000`: an infinite `PERIOD = T0 - TT1` is a
    /// `mesa_error` once `FIRST == 1`.
    #[test]
    fn check_cycle_completed_stops_on_bad_period() {
        let net =
            crate::micro::micro::get_or_load_net("o18_and_ne22.net", None)
                .expect("net");
        let ctrl = StarControls {
            rsp_flag: true,
            ..StarControls::default()
        };
        let mut model = StarModel::new(
            2,
            net.chem_id.clone(),
            StarJobControls::default(),
            ctrl,
        );
        let dc = RspDerivedConsts::from_config(&model.controls.rsp, 2);
        model.model_number = 5;
        model.v[0] = -1.0;
        model.r[0] = dc.sunr;
        model.csound[0] = 1.0e6;
        let rsp = &mut model.aux.rsp;
        rsp.ull = 1.0;
        rsp.have_set_velocities = true;
        rsp.period_lin = 0.0;
        rsp.rmin = -1.0e99;
        rsp.first = 1;
        rsp.tt1 = f64::NEG_INFINITY;
        assert!(check_cycle_completed(&mut model, &dc).is_err());
    }

    /// `star/private/rsp_def.f90:108`: `PERIODLIN` starts as the `-finit-real=snan`
    /// signalling NaN (`utils/makefile_header:132`, `#1727`).
    #[test]
    fn rsp_state_new_initializes_period_lin_to_snan() {
        let rsp = crate::rsp::def::RspState::new(4);
        assert_eq!(rsp.period_lin.to_bits(), 0x7FF4_0000_0000_0000);
    }

    /// `star/private/rsp.f90:804-807, 877-879` (`star/make/rsp.o:0x1715-0x171e`):
    /// `WORK(I) = WORK(I) + pdv_term - eq_term` evaluates left-associatively as
    /// `(WORK(I) + pdv_term) - eq_term`, not `WORK(I) + (pdv_term - eq_term)`.
    #[test]
    fn work_integrals_group_left_to_right_in_calculate_and_get_grpdv() {
        let net =
            crate::micro::micro::get_or_load_net("o18_and_ne22.net", None)
                .expect("net");
        let ctrl = StarControls {
            rsp_flag: true,
            ..StarControls::default()
        };
        let mut model = StarModel::new(
            1,
            net.chem_id.clone(),
            StarJobControls::default(),
            ctrl,
        );
        let dc = RspDerivedConsts::from_config(&model.controls.rsp, 1);
        model.dm[0] = 1.0;
        model.dt = 1.0;
        // Choose `work = 2^52` (ULP = 1.0), `pdv = 0.75`, `eq = 0.25` so that
        // `(2^52 + 0.75) - 0.25 = 2^52 + 1.0 != 2^52 = 2^52 + (0.75 - 0.25)`
        // in IEEE-754 float64.
        let work0 = (1_u64 << 52) as f64;
        let pdv = 0.75_f64;
        let eq = 0.25_f64;
        let expected_left = (work0 + pdv) - eq;
        let wrong_right = work0 + (pdv - eq);
        assert_ne!(expected_left.to_bits(), wrong_right.to_bits());

        // `calculate_work_integrals` (`rsp.f90:877-879`)
        let mut m_calc = model.clone();
        m_calc.aux.rsp.inside = 1;
        m_calc.aux.rsp.iwork = 1;
        m_calc.aux.rsp.ekdel = 1.0;
        m_calc.aux.rsp.work[0] = work0;
        m_calc.aux.rsp.vv0[0] = 2.0;
        m_calc.aux.rsp.vol_start[0] = 1.0;
        m_calc.aux.rsp.ppp0[0] = pdv;
        m_calc.aux.rsp.pgas_start[0] = pdv;
        m_calc.aux.rsp.prad_start[0] = 0.0;
        m_calc.aux.rsp.eq_rsp[0] = eq;
        super::calculate_work_integrals(&mut m_calc, &dc, None)
            .expect("calculate_work_integrals");
        assert_eq!(m_calc.aux.rsp.pdvwork.to_bits(), expected_left.to_bits());
        assert_eq!(m_calc.aux.rsp.grpdv.to_bits(), expected_left.to_bits());

        // `get_grpdv` (`rsp.f90:804-807`)
        let mut m_gr = model;
        m_gr.aux.rsp.ekdel = 1.0;
        m_gr.aux.rsp.work[0] = work0;
        m_gr.aux.rsp.vv0[0] = 2.0;
        m_gr.aux.rsp.vol_rsp[0] = 1.0;
        m_gr.aux.rsp.ppp0[0] = pdv;
        m_gr.pgas[0] = pdv;
        m_gr.prad[0] = 0.0;
        m_gr.aux.rsp.eq_rsp[0] = eq;
        super::get_grpdv(&mut m_gr, &dc);
        assert_eq!(m_gr.aux.rsp.pdvwork.to_bits(), expected_left.to_bits());
        assert_eq!(m_gr.aux.rsp.grpdv.to_bits(), expected_left.to_bits());
    }
}
