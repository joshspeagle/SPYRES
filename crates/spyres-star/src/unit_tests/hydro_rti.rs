// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `hydro/rti.rs`.

use crate::controls::error_layout::StarError;
use crate::controls::{StarControls, StarJobControls};
use crate::hydro::eqns::HenyeySystem;
use crate::hydro::rti::do1_dalpha_rti_dt_eqn;
use crate::state::model::StarModel;

const NZ: usize = 5;

/// Five-cell synthetic model with an `alpha_RTI` variable, every input
/// of the equation set by hand, and distinct start and current values so
/// that a read of the wrong array changes the residual.
fn rti_model() -> StarModel {
    let controls = StarControls {
        rti_flag: true,
        u_flag: true,
        rti_a: 1.0e-3,
        rti_b: 2.5,
        rti_d: 3.0,
        rti_max_alpha: 0.5,
        alpha_rti_diffusion_factor: 0.7,
        alpha_rti_src_min_q: 0.0,
        alpha_rti_src_max_q: 1.0,
        ..StarControls::default()
    };
    let mut m =
        StarModel::new(NZ, vec![1], StarJobControls::default(), controls);
    m.dt = 3.0;
    m.r_center = 2.0e8;
    m.q = vec![1.0, 0.8, 0.6, 0.4, 0.2];
    m.dm = vec![1.1e30, 1.3e30, 0.9e30, 1.7e30, 1.2e30];
    m.aux.alpha_rti = vec![0.1, 0.3, 0.7, 0.2, 0.05];
    m.aux.alpha_rti_start = vec![0.1, 0.2, 0.4, 0.6, 0.0];
    m.aux.dxh_alpha_rti = vec![0.01, 0.07, 0.29, -0.3, 0.04];
    m.aux.sig_rti = vec![0.0, 3.0e29, 7.0e29, 2.0e29, 5.0e29];
    m.aux.dpdr_drhodr_info = vec![0.0, -4.0e-9, -2.5e-7, -1.0e-8, 0.0];
    m.aux.rho_start = vec![1.0e-3, 3.0e-3, 7.0e-3, 2.0e-2, 5.0e-2];
    m.aux.r_start = vec![9.0e12, 7.0e12, 5.0e12, 3.0e12, 1.0e12];
    m.aux.csound_start = vec![1.0e6, 2.0e6, 3.0e6, 4.0e6, 5.0e6];
    // Current values that differ from the start values the equation
    // must use (`hydro_alpha_rti_eqns.f90:69-70, 114`).
    m.rho = vec![1.0; NZ];
    m.r = vec![1.0; NZ];
    m.csound = vec![1.0; NZ];
    m
}

fn eval(m: &mut StarModel, k: usize, x_scale_equ: f64) -> HenyeySystem {
    let nvar = m.layout.nvar_hydro;
    let i_equ = m.layout.i_dalpha_rti_dt.expect("i_dalpha_rti_dt");
    let mut x_scale = vec![1.0_f64; NZ * nvar];
    for z in 0..NZ {
        x_scale[z * nvar + i_equ] = x_scale_equ;
    }
    let mut sys = HenyeySystem::new(NZ, nvar, x_scale);
    do1_dalpha_rti_dt_eqn(m, k, &mut sys).expect("rti eqn");
    sys
}

/// Residual at `k = 2` written out operation by operation in upstream's
/// order, with each division by an `auto_diff` value as `x*(1/y)`
/// (`div_self_real`), and compared bit for bit.
#[test]
fn test_rti_residual_matches_upstream_operation_order_bitwise() {
    let mut m = rti_model();
    let k = 2;
    let sys = eval(&mut m, k, 600.0);
    let nvar = m.layout.nvar_hydro;
    let i_equ = m.layout.i_dalpha_rti_dt.expect("i_dalpha_rti_dt");

    let fac = 0.7_f64;
    let (a_m1, a_00, a_p1) = (0.3_f64, 0.7_f64, 0.2_f64);
    let sig00 = fac * 7.0e29;
    let sigp1 = fac * 2.0e29;
    let flux00 = -((a_m1 - a_00) * sig00);
    let fluxp1 = -((a_00 - a_p1) * sigp1);
    let dadt_mix = (1.0 / 0.9e30) * (fluxp1 - flux00);
    // `a_00 = 0.7 > RTI_max_alpha = 0.5`, so `max(1, a_00/max)` takes
    // `a_00*(1/max)`.
    let ratio = (1.0 / 0.5) * a_00;
    assert!(ratio > 1.0);
    let rti_d = ratio * 3.0;
    let rmid = 0.5 * (5.0e12 + 3.0e12);
    let source_minus = (1.0 / rmid) * (rti_d * a_00 * 3.0e6);
    // `alpha_RTI_start(2) = 0.4 < 0.5`: the growth source is on.
    let instability = 2.5e-7_f64.sqrt();
    let a_plus_b_div_rho = (1.0 / 7.0e-3) * (a_00 * 2.5 + 1.0e-3);
    let source_plus = a_plus_b_div_rho * instability;
    let dadt_expected = dadt_mix + (source_plus - source_minus);
    let dadt_actual = 0.29 / 3.0;
    let eqn_scale = 1.0_f64.max(600.0 / 3.0);
    let resid = (1.0 / eqn_scale) * (dadt_expected - dadt_actual);

    assert_eq!(sys.equ[k * nvar + i_equ].to_bits(), resid.to_bits());
    assert_eq!(
        m.aux.source_minus_alpha_rti[k].to_bits(),
        source_minus.to_bits()
    );
    assert_eq!(
        m.aux.source_plus_alpha_rti[k].to_bits(),
        source_plus.to_bits()
    );
}

/// The three Jacobian entries match central finite differences of the
/// residual, with `dxh_alpha_RTI(k)` moving one for one with
/// `alpha_RTI(k)` as the solver's `solver_dx` does
/// (`solver_support.f90:1259-1260`), in both the saturated
/// (`a_00 > RTI_max_alpha`) and unsaturated cells.
#[test]
fn test_rti_jacobian_entries_match_central_differences() {
    for k in 1..NZ - 1 {
        let mut m = rti_model();
        let sys = eval(&mut m, k, 600.0);
        let nvar = m.layout.nvar_hydro;
        let i_var = m.layout.i_alpha_rti.expect("i_alpha_rti");
        let i_equ = m.layout.i_dalpha_rti_dt.expect("i_dalpha_rti_dt");
        let row = k * nvar * nvar + i_equ * nvar + i_var;
        let blocks = [
            (k - 1, sys.lblk[row]),
            (k, sys.dblk[row]),
            (k + 1, sys.ublk[row]),
        ];
        // `add_partial` stores `v*x_scale(i_alpha_RTI, kv)`, and here
        // `i_alpha_RTI == i_dalpha_RTI_dt` with `x_scale = 600`.
        assert_eq!(i_var, i_equ);
        for (kv, scaled) in blocks {
            let analytic = scaled / 600.0;
            let eps = 1.0e-7;
            let mut resid = [0.0_f64; 2];
            for (slot, sign) in [(0, 1.0), (1, -1.0)] {
                let mut mp = rti_model();
                mp.aux.alpha_rti[kv] += sign * eps;
                mp.aux.dxh_alpha_rti[kv] += sign * eps;
                resid[slot] = eval(&mut mp, k, 600.0).equ[k * nvar + i_equ];
            }
            let fd = (resid[0] - resid[1]) / (2.0 * eps);
            assert!(
                (fd - analytic).abs() <= 1.0e-6 * fd.abs().max(1.0e-12),
                "k={k} kv={kv}: fd={fd} analytic={analytic}"
            );
        }
    }
}

/// `dadt_actual` is `dxh_alpha_RTI(k)/dt`, not `(a_00 - a_start)/dt`
/// (`hydro_alpha_rti_eqns.f90:154`): changing `dxh_alpha_RTI(k)` alone
/// moves the residual by `-ddxh/dt/eqn_scale`.
#[test]
fn test_rti_dadt_actual_reads_dxh_alpha_rti() {
    let k = 1;
    let mut m0 = rti_model();
    let r0 = eval(&mut m0, k, 1.0).equ;
    let mut m1 = rti_model();
    m1.aux.dxh_alpha_rti[k] += 0.3;
    let r1 = eval(&mut m1, k, 1.0).equ;
    let nvar = m0.layout.nvar_hydro;
    let i_equ = m0.layout.i_dalpha_rti_dt.expect("i_dalpha_rti_dt");
    let d = r1[k * nvar + i_equ] - r0[k * nvar + i_equ];
    assert!((d - (-0.3 / 3.0)).abs() <= 1.0e-15, "d={d}");
}

/// At the surface cell there is no `em1` entry and at the centre cell
/// no `ep1` entry, and the centre cell's `rmid` uses `R_center`
/// (`hydro_alpha_rti_eqns.f90:116-120`, `star_utils.f90:3069`).
#[test]
fn test_rti_boundary_cells_skip_outer_partials_and_use_r_center() {
    let mut m = rti_model();
    let nvar = m.layout.nvar_hydro;
    let i_var = m.layout.i_alpha_rti.expect("i_alpha_rti");
    let i_equ = m.layout.i_dalpha_rti_dt.expect("i_dalpha_rti_dt");
    let sys = eval(&mut m, NZ - 1, 1.0);
    let row = (NZ - 1) * nvar * nvar + i_equ * nvar + i_var;
    assert_eq!(sys.ublk[row], 0.0);
    let rmid = 0.5 * (1.0e12 + 2.0e8);
    let ratio = (1.0 / 0.5) * 0.05_f64;
    let rti_d = ratio.max(1.0) * 3.0;
    let source_minus = (1.0 / rmid) * (rti_d * 0.05 * 5.0e6);
    assert_eq!(
        m.aux.source_minus_alpha_rti[NZ - 1].to_bits(),
        source_minus.to_bits()
    );
    // `dPdr_dRhodr_info(nz) = 0`: no growth source.
    assert_eq!(m.aux.source_plus_alpha_rti[NZ - 1], 0.0);

    let mut m = rti_model();
    let sys = eval(&mut m, 0, 1.0);
    assert_eq!(sys.lblk[i_equ * nvar + i_var], 0.0);
    assert_ne!(sys.dblk[i_equ * nvar + i_var], 0.0);
}

/// `alpha_RTI_start(k) >= RTI_max_alpha` turns the growth source off
/// (`hydro_alpha_rti_eqns.f90:136-140`), and `a_00 <= 0` or
/// `RTI_D <= 0` turns the sink off (`:111-112`).
#[test]
fn test_rti_source_gates() {
    let mut m = rti_model();
    m.aux.alpha_rti_start[1] = 0.5;
    let _ = eval(&mut m, 1, 1.0);
    assert_eq!(m.aux.source_plus_alpha_rti[1], 0.0);
    assert!(m.aux.source_minus_alpha_rti[1] > 0.0);

    let mut m = rti_model();
    m.aux.alpha_rti[1] = 0.0;
    let _ = eval(&mut m, 1, 1.0);
    assert_eq!(m.aux.source_minus_alpha_rti[1], 0.0);
    assert!(m.aux.source_plus_alpha_rti[1] > 0.0);

    let mut m = rti_model();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rti_d = 0.0;
    }).unwrap();
    let _ = eval(&mut m, 1, 1.0);
    assert_eq!(m.aux.source_minus_alpha_rti[1], 0.0);
}

/// `xh(i_alpha_RTI,:)` is stored unclamped in `alpha_rti_xh`:
/// `unpack_xh` reads `alpha_RTI = max(0, xh)` and keeps the raw value
/// (`hydro_vars.f90:343`), and `pack_xh` writes the raw value back. A
/// `NaN` gives `alpha_RTI = 0`, as gfortran's `max(0d0, NaN)` does at run
/// time, and stays in `xh`.
#[test]
fn test_xh_keeps_unclamped_alpha_rti() {
    let mut m = rti_model();
    m.aux.alpha_rti_xh.clone_from(&m.aux.alpha_rti);
    m.pack_xh();
    let nv = m.layout.nvar_hydro;
    let ia = m.layout.i_alpha_rti.expect("i_alpha_rti");
    m.xh[ia] = -0.01;
    m.xh[nv + ia] = 0.25;
    m.xh[2 * nv + ia] = f64::from_bits(0x7FF8_0000_0000_0000);
    m.unpack_xh();
    assert_eq!(m.aux.alpha_rti[0], 0.0);
    assert_eq!(m.aux.alpha_rti[1], 0.25);
    assert_eq!(m.aux.alpha_rti[2], 0.0);
    assert_eq!(m.aux.alpha_rti_xh[0], -0.01);
    m.pack_xh();
    assert_eq!(m.xh[ia], -0.01);
    assert_eq!(m.xh[2 * nv + ia].to_bits(), 0x7FF8_0000_0000_0000);
    // A write of `alpha_RTI` alone does not move `xh`; upstream writes
    // `xh(i_alpha_RTI,k)` explicitly where it means to.
    m.aux.alpha_rti[0] = 0.3;
    m.pack_xh();
    assert_eq!(m.xh[ia], -0.01);
}

/// When `set_lnT_for_energy` fails in `RTI_check_after_converge`, MESA
/// returns with the step accepted (`struct_burn_mix.f90:633, 644-649`):
/// cell `k` keeps the floor energy and its `lnE`, its `lnT` and velocity
/// are unchanged, and later cells are not visited.
#[test]
fn test_rti_check_after_converge_accepts_failed_lnt_inversion() {
    let mut m = rti_model();
    m.aux.alpha_rti_xh.clone_from(&m.aux.alpha_rti);
    m.pack_xh();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rti_energy_floor = f64::INFINITY;
    }).unwrap();
    m.aux.alpha_rti = vec![0.1, 0.2, 0.3, 0.4, 0.5];
    m.energy = vec![1.0e15; NZ];
    m.ln_e = vec![spyres_math::log(1.0e15); NZ];
    m.ln_t = vec![15.0; NZ];
    m.u = vec![1.0e7, 2.0e7, 3.0e7, 4.0e7, 5.0e7];
    let (lnt0, u0) = (m.ln_t.clone(), m.u.clone());
    crate::solver::support::rti_check_after_converge(&mut m)
        .expect("the step is accepted");
    assert_eq!(m.energy[0], f64::INFINITY);
    assert_eq!(m.ln_e[0], f64::INFINITY);
    assert_eq!(m.ln_t, lnt0);
    assert_eq!(m.u, u0);
    assert_eq!(&m.energy[1..], &[1.0e15; NZ - 1]);
}

/// `set_dPdr_dRhodr_info` runs once per step: a non-negative
/// `dPdr_dRhodr_info(1)` means already set, a bad one is an error, and
/// the reset sentinel makes it compute again (`mix_info.f90:2139-2143`).
#[test]
fn test_dpdr_drhodr_info_is_set_once_per_reset() {
    use crate::hydro::rti::{reset_dpdr_drhodr_info, set_dpdr_drhodr_info};
    let mut m = rti_model();
    m.peos = vec![5.0e10, 4.0e10, 3.0e10, 2.0e10, 1.0e10];
    m.rho = vec![1.0e-3, 3.0e-3, 2.0e-3, 5.0e-3, 4.0e-3];
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.alpha_rti_src_min_v_div_cs = -1.0;
    }).unwrap();
    let kept = m.aux.dpdr_drhodr_info.clone();
    set_dpdr_drhodr_info(&mut m).expect("already set");
    assert_eq!(m.aux.dpdr_drhodr_info, kept);

    reset_dpdr_drhodr_info(&mut m);
    assert!(m.aux.dpdr_drhodr_info.iter().all(|&d| d == -1.0e99));
    set_dpdr_drhodr_info(&mut m).expect("computed");
    assert_eq!(m.aux.dpdr_drhodr_info[0], 0.0);
    // `dPdr_info` and `dRhodr_info` are stored with their product
    // (`mix_info.f90:2219-2223`).
    for k in 0..NZ {
        let p = m.aux.dpdr_info[k] * m.aux.drhodr_info[k];
        assert_eq!(m.aux.dpdr_drhodr_info[k], p.min(0.0));
    }
    assert!(m.aux.dpdr_drhodr_info.iter().all(|&d| d <= 0.0));
    assert_ne!(m.aux.dpdr_drhodr_info, kept);

    m.aux.dpdr_drhodr_info[0] = f64::INFINITY;
    assert!(set_dpdr_drhodr_info(&mut m).is_err());
}

/// `RTI_check_after_converge` sets `u` from its kinetic energy for every
/// cell with `alpha_RTI >= 1d-10` and for `k == nz`, even when the energy
/// is above `RTI_energy_floor`, and leaves the other cells alone
/// (`struct_burn_mix.f90:633-674`).
#[test]
fn test_rti_check_after_converge_round_trips_u_through_ke() {
    let mut m = rti_model();
    m.pack_xh();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rti_energy_floor = 0.0;
    }).unwrap();
    m.aux.alpha_rti = vec![0.1, 0.0, 1.0e-11, 0.3, 0.0];
    m.energy = vec![1.0e15; NZ];
    m.u = vec![7.18118198080426604e7, 3.0e5, -2.5e6, -1.234567e7, 3.3e7];
    let before = m.u.clone();
    crate::solver::support::rti_check_after_converge(&mut m)
        .expect("rti check");
    let nv = m.layout.nvar_hydro;
    let iu = m.layout.i_u.expect("i_u");
    for k in 0..NZ {
        let selected = k + 1 == NZ || m.aux.alpha_rti[k] >= 1.0e-10;
        let want = if selected {
            let old_ie = m.energy[k] * m.dm[k];
            let old_ke = 0.5 * m.dm[k] * before[k] * before[k];
            let new_ke = (old_ke + old_ie - old_ie).max(0.0);
            let new_u = (new_ke / (0.5 * m.dm[k])).sqrt();
            if before[k] > 0.0 {
                new_u
            } else {
                -new_u
            }
        } else {
            before[k]
        };
        assert_eq!(m.u[k].to_bits(), want.to_bits(), "k={k}");
        if selected {
            assert_eq!(m.xh[k * nv + iu].to_bits(), want.to_bits());
        }
    }
}

/// `set_abs_du_div_cs` stores `|du| + cs` from the start velocities, the
/// windowed maximum `csound` and, at cells 2 and `nz`, `csound_start`
/// (`star_utils.f90:1287-1310`); `min_dr_div_cs` reads the stored values,
/// so a later change of `csound` leaves them alone.
#[test]
fn test_abs_du_div_cs_is_stored_and_read_by_min_dr_div_cs() {
    let mut m = rti_model();
    m.u_start = vec![1.0e7, 3.0e7, 2.0e7, 2.5e7, 9.0e6];
    m.csound = vec![4.0e6, 6.0e6, 5.0e6, 7.0e6, 3.0e6];
    m.aux.csound_start = vec![1.0e6, 2.0e6, 3.0e6, 4.0e6, 5.0e6];
    crate::io::history::set_abs_du_div_cs(&mut m);
    let us = m.u_start.clone();
    // Cell 3 (0-based 2): `max(|du|)` plus the window's maximum `csound`.
    let du2 = (us[2] - us[3]).abs().max((us[2] - us[1]).abs());
    assert_eq!(m.aux.abs_du_plus_cs[2], du2 + 7.0e6);
    // Cells `nz` and 2 use `csound_start`, and cell 1 copies cell 2.
    assert_eq!(m.aux.abs_du_plus_cs[4], (us[4] - us[3]).abs() + 5.0e6);
    assert_eq!(m.aux.abs_du_plus_cs[1], (us[1] - us[2]).abs() + 2.0e6);
    assert_eq!(m.aux.abs_du_plus_cs[0], m.aux.abs_du_plus_cs[1]);
    let stored = m.aux.abs_du_plus_cs.clone();
    m.csound = vec![1.0; NZ];
    assert_eq!(m.aux.abs_du_plus_cs, stored);
}

/// A layout with `i_alpha_RTI` but no `i_dalpha_RTI_dt` is an error, not
/// a silent skip.
#[test]
fn test_rti_missing_equation_index_is_an_error() {
    let mut m = rti_model();
    m.layout.i_dalpha_rti_dt = None;
    let nvar = m.layout.nvar_hydro;
    let mut sys = HenyeySystem::new(NZ, nvar, vec![1.0; NZ * nvar]);
    let err = do1_dalpha_rti_dt_eqn(&mut m, 1, &mut sys);
    assert!(matches!(err, Err(StarError::InvalidInput(_))));
}
