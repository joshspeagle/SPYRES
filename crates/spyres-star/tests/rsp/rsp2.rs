// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration tests for `RSP2` time-dependent turbulent convection kernels,
//! quintic $C^2$ enthalpy flux limiter, coupled profile residuals, pre-solver
//! stationary adjustment, and two-zone anchor-temperature remeshing
//! (`rsp2.rs`, `rsp2_eqns.rs`, and `rsp2_remesh.rs`, resolving Issue #5).

use std::path::Path;

use spyres_const::{BOLTZ_SIGMA, PI, PI4};
use spyres_star::init::zams::load_zams_model;
use spyres_star::{
    compute_rsp2_uq_face, eval_henyey_equations, eval_rsp2_face,
    eval_rsp2_hp_face_zone, eval_rsp2_profile_equations, eval_rsp2_zone,
    read_mod_str, remesh_for_rsp2, rsp2_adjust_vars_before_call_solver,
    rsp2_flux_limiter, rsp_total_energy_integrals, set_hydro_vars,
    solve_stationary_rsp2_w, star_evolve_step, Rsp2Config, StarControls,
    StarJobControls, StarModel, X_ALFAS, X_GAMMAR,
};

#[test]
fn test_rsp2_flux_limiter_is_c2_continuous_across_transition_endpoints() {
    let (fl_lo, dfl_lo) = rsp2_flux_limiter(0.95 - 1.0e-12);
    let (fl_at0, dfl_at0) = rsp2_flux_limiter(0.95);
    assert!((fl_at0 - 0.95).abs() <= 1.0e-15);
    assert!((dfl_at0 - 1.0).abs() <= 1.0e-15);
    assert!((fl_lo - fl_at0).abs() <= 2.0e-12);
    assert!((dfl_lo - dfl_at0).abs() <= 2.0e-11);

    let (fl_at1, dfl_at1) = rsp2_flux_limiter(1.0);
    let (fl_hi, dfl_hi) = rsp2_flux_limiter(1.05);
    let (fl_just_below1, dfl_just_below1) = rsp2_flux_limiter(1.0 - 1.0e-7);
    assert!((fl_at1 - 1.0).abs() <= 1.0e-15);
    assert!(dfl_at1.abs() <= 1.0e-15);
    assert!((fl_hi - 1.0).abs() <= 1.0e-15 && dfl_hi == 0.0);
    assert!((fl_just_below1 - 1.0).abs() <= 1.0e-12);
    assert!(dfl_just_below1.abs() <= 1.0e-10);

    // Numerical second derivative FL''(X) = d(FL')/dX vanishes at X = 0.95^+ and X = 1.0^-
    // (with exact Taylor remainder |0.5 * FL''' * h| <= 1.2e4 * 1e-8 = 1.2e-4).
    let h = 1.0e-8;
    let (_, d_near_095) = rsp2_flux_limiter(0.95 + h);
    let (_, d_near_100) = rsp2_flux_limiter(1.0 - h);
    let d2fl_095 = (d_near_095 - dfl_at0) / h;
    let d2fl_100 = (dfl_at1 - d_near_100) / h;
    assert!(d2fl_095.abs() <= 2.0e-4);
    assert!(d2fl_100.abs() <= 2.0e-4);
}

#[test]
fn test_rsp2_zone_chi_dr_eq_and_uq_match_upstream_hydro_rsp2_equations() {
    let cfg = Rsp2Config::default();
    let w = 2.5e5_f64;
    let t = 4.2e4_f64;
    let rho = 2.0e-6_f64;
    let p = 1.1e7_f64;
    let cp = 2.8e8_f64;
    let grad_ad = 0.38_f64;
    let delta = 1.35_f64;
    let kappa = 1.8_f64;
    let hp_cell = 8.0e9_f64;
    let grad_t = 0.62_f64;
    let r_out = 3.02e12_f64;
    let r_in = 3.00e12_f64;
    let u_out = -1.2e6_f64;
    let u_in = -1.0e6_f64;
    let dm = 4.0e28_f64;

    let zone_out = eval_rsp2_zone(
        w, t, rho, p, cp, grad_ad, delta, kappa, hp_cell, grad_t, r_out, r_in,
        u_out, u_in, dm, 0.0, &cfg,
    );

    // Exact oracle for compute_Chi_cell (`hydro_rsp2.f90:717-757`)
    let du_over_r = (u_out / r_out) - (u_in / r_in);
    let r6 = f64::midpoint(spyres_math::pow6(r_out), spyres_math::pow6(r_in));
    let chi_oracle = (16.0 / 3.0)
        * PI
        * (cfg.alfam * cfg.alfa / dm)
        * rho
        * rho
        * r6
        * du_over_r
        * hp_cell
        * w;
    assert!(
        (zone_out.chi_turb - chi_oracle).abs() / chi_oracle.abs() <= 1.0e-15
    );

    // Exact oracle for compute_Eq_cell (`hydro_rsp2.f90:820-839`)
    let eq_oracle = PI4 * chi_oracle * du_over_r / dm;
    assert!((zone_out.eq_visc - eq_oracle).abs() / eq_oracle.abs() <= 1.0e-15);

    // Exact oracle for compute_Dr (`hydro_rsp2.f90:907-934`, single Cp, no delta)
    let dr_oracle = w
        * w
        * 4.0
        * BOLTZ_SIGMA
        * spyres_math::pow2(X_GAMMAR * cfg.gammar / cfg.alfa)
        * spyres_math::pow3(t)
        / (rho * rho * cp * kappa * hp_cell * hp_cell);
    assert!((zone_out.sink_dr - dr_oracle).abs() / dr_oracle <= 1.0e-15);

    // Exact oracle for compute_PII_face (`hydro_rsp2.f90:546-608`)
    let face_out = eval_rsp2_face(
        3.01e12,
        1.0e34,
        6.67430e-8,
        p,
        rho,
        t,
        cp,
        grad_ad,
        kappa,
        w,
        0.9 * w,
        spyres_math::pow4(1.02 * t),
        spyres_math::pow4(0.98 * t),
        16.3,
        16.1,
        zone_out.chi_turb,
        du_over_r,
        dm,
        &cfg,
    );
    let pi_oracle = X_ALFAS * cfg.alfa * cp * face_out.y_face;
    assert!((face_out.pi_face - pi_oracle).abs() / pi_oracle.abs() <= 1.0e-15);

    // Exact oracle for compute_Uq_face (`hydro_rsp2.f90:785-817`)
    let uq = compute_rsp2_uq_face(1.2 * chi_oracle, chi_oracle, 3.01e12, dm);
    let uq_oracle = PI4 * (0.2 * chi_oracle) / (3.01e12 * dm);
    assert!((uq - uq_oracle).abs() / uq_oracle.abs() <= 1.0e-15);

    // Stationary root satisfies S(w) - D(w) - D_r(w) == 0 to < 1e-14
    let w_eq = solve_stationary_rsp2_w(
        t, rho, p, cp, grad_ad, delta, kappa, hp_cell, grad_t, &cfg,
    );
    let z_eq = eval_rsp2_zone(
        w_eq, t, rho, p, cp, grad_ad, delta, kappa, hp_cell, grad_t, r_out,
        r_in, 0.0, 0.0, dm, 0.0, &cfg,
    );
    assert!(z_eq.de_t_dt.abs() / z_eq.source_s.abs().max(1.0) <= 1.0e-14);
}

#[test]
fn test_remesh_for_rsp2_and_profile_equations_preserve_mass_and_monotonic_radius(
) {
    let mut controls = StarControls {
        rsp2_flag: true,
        zbase: 0.02,
        ..Default::default()
    };
    // `Hp_face_for_rsp2_eqn` stops with `alt_scale_height_flag`
    // (`star/private/hydro_rsp2.f90:268-269`).
    controls.mix_wind.alt_scale_height_flag = false;
    controls.rsp2.nz = 120;
    controls.rsp2.nz_outer = 30;
    controls.rsp2.t_anchor = 2.5e4;
    controls.rsp2.dq_1_factor = 2.0;
    controls.rsp2.use_tdc_enthalpy_flux_limiter = true;

    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    let mstar_before = model.mstar;
    let xmstar_before = model.xmstar;
    assert!(model.nz > 120);

    spyres_star::rsp::rsp2_remesh::seed_rsp2_w_from_mlt_vc_if_needed(
        &mut model,
    )
    .expect("seed w");

    remesh_for_rsp2(&mut model).expect("remesh_for_rsp2");

    // `set_vars` after `remesh_for_RSP2` (`star/private/set_flags.f90:418`).

    spyres_star::hydro::vars::set_hydro_vars(&mut model, false, false)
        .expect("set_vars after remesh");
    assert_eq!(model.nz, 120);
    assert!((model.mstar - mstar_before).abs() / mstar_before <= 1.0e-14);
    assert!((model.xmstar - xmstar_before).abs() / xmstar_before <= 1.0e-14);

    // Verify uniform outer zone mass spacing (`dm[1..30]` equal, `dm[0] == 2 * dm[1]`)
    assert!((model.dm[0] - 2.0 * model.dm[1]).abs() / model.dm[1] <= 1.0e-12);
    for k in 1..30 {
        assert!((model.dm[k] - model.dm[1]).abs() / model.dm[1] <= 1.0e-12);
    }

    // Verify strictly decreasing radius from surface to center and normalized species
    for k in 0..model.nz {
        let r_next = if k + 1 < model.nz {
            model.r[k + 1]
        } else {
            model.r_center
        };
        assert!(model.r[k] > r_next);
        let sum_xa: f64 = model.cell_xa(k).iter().sum();
        assert!((sum_xa - 1.0).abs() <= 1.0e-14);
        assert!(eval_rsp2_hp_face_zone(&model, k) > 0.0);
    }

    model.dt = 100.0;
    set_hydro_vars(&mut model, false, false).expect("hydro_vars");
    spyres_star::record_start_of_step_energy_integrals(&mut model);
    rsp2_adjust_vars_before_call_solver(&mut model).expect("RSP2 routine");
    let res = eval_rsp2_profile_equations(&mut model).expect("RSP2 routine");
    assert_eq!(res.equ_l.len(), 120);
    assert_eq!(res.equ_hp.len(), 120);
    assert_eq!(res.equ_etrb.len(), 120);
    assert!(res.equ_l.iter().all(|x| x.is_finite()));
    // `remesh_for_RSP2` sets `Hp_face` from the hydrostatic `Peos` of
    // `revise_lnT_for_QHSE` (`star/private/hydro_rsp2_support.f90:421-441`);
    // the following `set_vars` replaces `Peos` with the EOS value, so the
    // `Hp` residuals are not zero before the first solve.
    assert!(res.equ_hp.iter().all(|x| x.is_finite()));
    assert!(res.equ_etrb.iter().all(|x| x.is_finite()));
    assert!(model.aux.rsp.w.iter().any(|&w| w > 0.0));
}

fn build_rsp2_jacobian_test_model() -> StarModel {
    let mut controls = StarControls {
        v_flag: true,
        rsp2_flag: true,
        mixing_length_alpha: 1.5,
        use_zero_pgas_outer_bc: true,
        using_velocity_time_centering: true,
        include_p_in_velocity_time_centering: true,
        include_l_in_velocity_time_centering: true,
        p_theta_for_velocity_time_centering: 0.6,
        l_theta_for_velocity_time_centering: 0.7,
        max_logt_for_include_p_and_l_in_velocity_time_centering: 99.0,
        zbase: 0.02,
        ..Default::default()
    };
    // `Hp_face_for_rsp2_eqn` stops with `alt_scale_height_flag`
    // (`star/private/hydro_rsp2.f90:268-269`).
    controls.mix_wind.alt_scale_height_flag = false;
    controls.rsp2.nz = 60;
    controls.rsp2.nz_outer = 20;
    controls.rsp2.t_anchor = 2.5e4;
    // Upstream `Ptrb = RSP2_alfap*x_ALFAP*rho*etrb**2`
    // (`star/private/star_utils.f90:3341-3342`) scales as `w**4`. With
    // `w ~ 1d5` cm/s, `RSP2_alfap = 1d-10` keeps `Ptrb` the size the test was
    // built for under the earlier `rho*w**2` form; `alfap = 1` makes `Ptrb`
    // exceed `Peos` by orders of magnitude.
    controls.rsp2.alfap = 1.0e-10;
    controls.rsp2.alfam = 0.25;
    controls.rsp2.alfat = 0.01;
    controls.rsp2.alfad = 1.0;
    controls.rsp2.alfar = 1.0;
    controls.rsp2.use_tdc_enthalpy_flux_limiter = true;
    controls.rsp2.num_outermost_cells_forced_nonturbulent = 2;
    controls.rsp2.nz_div_ibotom = 6.0;

    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    // `finish_load_model` runs before the `RSP2` remesh and lets a star
    // without saved `mlt_vc` set it (`star/private/read_model.f90:157-159`);
    // a built star starts with `okay_to_set_mlt_vc = .false.`
    // (`star/private/init.f90:541`).
    model.aux.okay_to_set_mlt_vc = true;
    spyres_star::rsp::rsp2_remesh::seed_rsp2_w_from_mlt_vc_if_needed(
        &mut model,
    )
    .expect("seed w");
    remesh_for_rsp2(&mut model).expect("remesh");
    // `set_vars` after `remesh_for_RSP2` (`star/private/set_flags.f90:418`):
    // `reset_starting_vectors` and then the `set_basic_vars` latch, which
    // gives `rho_start` the current `rho` (`star/private/hydro_vars.f90:80,
    // 719-723`).
    spyres_star::hydro::vars::set_vars(&mut model)
        .expect("set_vars after remesh");
    assert_eq!(model.layout.nvar_hydro, 7);
    assert!(model.aux.rsp.w.iter().any(|&w| w > 0.0));

    let nz = model.nz;
    let nz_f = f64::from(u32::try_from(nz).expect("nz fits u32"));
    for k in 0..nz {
        let phase = f64::from(u32::try_from(k).expect("k fits u32")) / nz_f;
        model.v[k] = 4.0e5 * (1.0 - phase) * spyres_math::cos(2.5 * phase);
        let w_k = 1.8e5 * spyres_math::sin(PI * phase).max(0.05);
        model.aux.rsp.w[k] = w_k;
    }
    model.ln_t[15] = model.ln_t[14] + 0.35;
    model.dt = 25.0;
    set_hydro_vars(&mut model, false, false).expect("hydro_vars");
    assert!(model.d_mix.iter().any(|&d| d > 0.0));
    for k in 0..nz {
        model.aux.rsp.hp_face[k] =
            1.03 * eval_rsp2_hp_face_zone(&model, k).max(1.0);
    }
    model.save_start_values().expect("save_start_values");
    spyres_star::record_start_of_step_energy_integrals(&mut model);
    for k in 0..nz {
        model.v[k] *= 1.04;
        model.ln_r[k] += 1.0e-4;
    }
    model.pack_xh();
    model.unpack_xh();
    model.set_rmid().expect("set_rmid");
    model
}

fn sync_rsp2_dxh_v(model: &mut StarModel) {
    model.aux.dxh_v.resize(model.nz, 0.0);
    for k in 0..model.nz {
        model.aux.dxh_v[k] = model.v[k] - model.v_start[k];
    }
}

#[test]
fn test_rsp2_24slot_analytical_jacobian_matches_finite_differences() {
    let mut model = build_rsp2_jacobian_test_model();
    let nz = model.nz;
    sync_rsp2_dxh_v(&mut model);
    let base_sys = eval_henyey_equations(&mut model, false).expect("base_sys");
    let nvar = base_sys.nvar;
    assert_eq!(nvar, 7);
    let xh_0 = model.xh.clone();

    let i_etrb = model.layout.i_turbulent_energy.expect("i_turbulent_energy");
    let i_equ_hp = model.layout.i_equ_hp.expect("i_equ_hp");
    let i_equ_l = model.layout.i_equ_l;
    let i_dv_dt = model.layout.i_dv_dt;
    let i_dlne = model.layout.i_dlne_dt;
    let lnd_var = model.layout.i_lnd;
    let temp_var = model.layout.i_lnt;

    for &k_row in &[0_usize, 15, nz - 1] {
        for dk in -1_i32..=1 {
            if (k_row == 0 && dk == -1) || (k_row + 1 == nz && dk == 1) {
                continue;
            }
            let col_zone = match dk {
                -1 => k_row - 1,
                0 => k_row,
                1 => k_row + 1,
                _ => unreachable!(),
            };
            for j_var in 0..nvar {
                let flat_idx = col_zone * nvar + j_var;
                let x_sc = base_sys.x_scale[flat_idx];
                let eps_scaled = 1.0e-6;
                let dx = eps_scaled * x_sc;

                model.xh.clone_from(&xh_0);
                model.xh[flat_idx] += dx;
                model.unpack_xh();
                sync_rsp2_dxh_v(&mut model);
                let sys_hi =
                    eval_henyey_equations(&mut model, false).expect("sys_hi");

                model.xh.clone_from(&xh_0);
                model.xh[flat_idx] -= dx;
                model.unpack_xh();
                sync_rsp2_dxh_v(&mut model);
                let sys_lo =
                    eval_henyey_equations(&mut model, false).expect("sys_lo");

                for &i_equ in &[i_equ_l, i_equ_hp, i_etrb, i_dv_dt, i_dlne] {
                    let fd = (sys_hi.equ[k_row * nvar + i_equ]
                        - sys_lo.equ[k_row * nvar + i_equ])
                        / (2.0 * eps_scaled);
                    let blk_slice = match dk {
                        -1 => &base_sys.lblk,
                        0 => &base_sys.dblk,
                        1 => &base_sys.ublk,
                        _ => unreachable!(),
                    };
                    let ana = blk_slice[(k_row * nvar + i_equ) * nvar + j_var];
                    if (k_row == 0 || k_row + 1 == nz)
                        && i_equ == i_etrb
                        && dk == 0
                        && (j_var == lnd_var || j_var == temp_var)
                    {
                        // Non-turbulent `resid = w_00 / s% csound(k)` treats
                        // `csound` as `real(dp)` non-AD (`star/private/hydro_rsp2.f90:311`),
                        // whereas full-EOS FD updates `csound(lnd, lnT)`.
                        assert_eq!(ana, 0.0);
                        continue;
                    }
                    let scale = ana.abs().max(fd.abs()).max(1.0e-6);
                    assert!(
                        (ana - fd).abs() <= 2.0e-4 * scale,
                        "Jacobian mismatch at k={k_row}, dk={dk}, equ={i_equ}, var={j_var}: ana={ana:.8e}, fd={fd:.8e}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_rsp2_coupled_henyey_evolution_on_blap_conserves_energy() {
    let mod_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/golden/rsp/rsp_BLAP_cycle0.mod");
    let text = std::fs::read_to_string(&mod_path).expect("rsp_BLAP_cycle0.mod");

    let mut controls = StarControls {
        v_flag: true,
        rsp2_flag: true,
        op_split_burn: true,
        do_burn: false,
        do_mix: false,
        dxdt_nuc_factor: 0.0,
        eps_nuc_factor: 0.0,
        non_nuc_neu_factor: 0.0,
        mix_factor: 0.0,
        mixing_length_alpha: 1.5,
        use_zero_pgas_outer_bc: true,
        use_pvsc_art_visc: true,
        pvsc_cq: 4.0,
        pvsc_zshock: 0.1,
        using_velocity_time_centering: true,
        include_p_in_velocity_time_centering: true,
        include_l_in_velocity_time_centering: true,
        use_p_d_1_div_rho_form_of_work_when_time_centering_velocity: true,
        zbase: 0.02,
        ..Default::default()
    };
    controls.rsp2.change_rsp_flag = true;
    controls.rsp2.new_rsp_flag = false;
    controls.rsp2.change_rsp2_flag = true;
    controls.rsp2.new_rsp2_flag = true;
    // Upstream `Ptrb = RSP2_alfap*x_ALFAP*rho*etrb**2`
    // (`star/private/star_utils.f90:3341-3342`) scales as `w**4`. With
    // `w ~ 1d5` cm/s, `RSP2_alfap = 1d-10` keeps `Ptrb` the size the test was
    // built for under the earlier `rho*w**2` form; `alfap = 1` makes `Ptrb`
    // exceed `Peos` by orders of magnitude.
    controls.rsp2.alfap = 1.0e-10;
    controls.rsp2.alfad = 1.0;
    controls.rsp2.alfam = 0.25;
    controls.rsp2.alfar = 1.0;
    controls.rsp2.alfat = 0.01;
    // With `RSP2_alfat /= 0`, `set_etrb_start_vars` reaches the `k == 1`
    // stop of `get_RSP2_alfa_beta_face_weights` unless the surface cell is
    // forced nonturbulent (`star/private/hydro_rsp2.f90:417, 1174`).
    controls.rsp2.num_outermost_cells_forced_nonturbulent = 1;
    // `Hp_face_for_rsp2_eqn` stops with `alt_scale_height_flag`
    // (`star/private/hydro_rsp2.f90:268-269`).
    controls.mix_wind.alt_scale_height_flag = false;
    controls.rsp2.nz = 150;
    controls.rsp2.nz_outer = 40;
    controls.rsp2.t_anchor = 5.0e4;
    controls.rsp2.dq_1_factor = 1.0;

    let mut model =
        read_mod_str(&text, controls, StarJobControls::default()).expect("mod");
    // The reader takes `RSP_flag`/`RSP2_flag` from the file's type bits
    // (`star/private/read_model.f90:352-353`): this is an RSP model.
    // `do_star_job_controls_after` (`star/job/run_star_support.f90:2091-2103`):
    // `set_RSP2_flag(.true.)` on the RSP model (`w = sqrt(max(0, Et_RSP))`,
    // `RSP_flag` off, `set_vars`, and `remesh_for_RSP2` under
    // `RSP2_remesh_when_load`, `star/private/set_flags.f90:371-420`), then
    // `set_RSP_flag(.false.)`.
    spyres_star::state::star_lib_ext::star_set_rsp2_flag(&mut model, true).expect("set_RSP2_flag");
    spyres_star::state::star_lib_ext::star_set_rsp_flag(&mut model, false).expect("set_RSP_flag");
    assert_eq!(model.nz, 150);

    model.dt = 2.0;
    model.dt_next = 2.0;
    model.override_controls_with("test:rsp2", "test setup", |__cfg| {
        __cfg.rsp.max_timestep = 5.0;
    }).unwrap();
    set_hydro_vars(&mut model, false, false).expect("hydro_vars");
    let (e0, _) = rsp_total_energy_integrals(&mut model);
    model.aux.total_energy = e0;
    model.aux.rsp.total_energy_old = e0;
    model.aux.cumulative_energy_error = 0.0;
    model.save_start_values().expect("save_start_values");
    model.save_old_values();

    for _ in 0..5 {
        let rep =
            star_evolve_step(&mut model, false, true, true).expect("rsp2 step");
        assert!(rep.converged);
    }
    let rel_e_err =
        (model.aux.cumulative_energy_error / model.aux.total_energy).abs();
    assert!(
        rel_e_err.is_finite() && rel_e_err <= 1.0e-4,
        "unexpected RSP2 cumulative relative energy error: {rel_e_err:.3e}"
    );
    assert!(model.v[0].is_finite() && model.v[0].abs() > 0.0);
    assert!(model.aux.rsp.w.iter().any(|&w| w > 0.0));
}

/// The &controls of the RSP2 remesh-on-load tests below.
const RSP2_REMESH_CONTROLS: &str = "\
&kap
   Zbase = 0.02d0
/
&controls
   initial_mass = 1.0
   initial_z = 0.02
   mixing_length_alpha = 1.5
   alt_scale_height_flag = .false.
   RSP2_nz = 80
   RSP2_nz_outer = 24
   RSP2_T_anchor = 2.5d4
   RSP2_alfap = 1.0
   RSP2_alfad = 1.0
   RSP2_alfam = 0.25
   RSP2_alfat = 0.01
   RSP2_alfar = 1.0
   RSP2_num_outermost_cells_forced_nonturbulent = 2
   RSP2_nz_div_IBOTOM = 6.0
/
";

/// Builds the 1 Msun ZAMS model of `star_job` + [`RSP2_REMESH_CONTROLS`].
fn rsp2_remesh_model(
    star_job: &str,
    tag: &str,
) -> Result<spyres_star::StarModel, spyres_star::controls::StarError> {
    use spyres_star::init::job_init::init_or_update_model_from_bundle;
    use spyres_star::inlist::runner::DefaultStarExtras;
    use spyres_star::{InlistBundle, InlistLoadOptions};

    let dir = std::env::temp_dir().join(format!(
        "spyres_rsp2_remesh_load_{tag}_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let inlist = format!("{star_job}{RSP2_REMESH_CONTROLS}");
    std::fs::write(dir.join("inlist"), inlist).expect("write inlist");
    let bundle = InlistBundle::from_file_with_options(
        &dir.join("inlist"),
        InlistLoadOptions::default(),
    )
    .expect("parse bundle");
    let model =
        init_or_update_model_from_bundle(&bundle, None, &mut DefaultStarExtras);
    let _ = std::fs::remove_dir_all(&dir);
    model
}

/// `change_RSP2_flag` on a model loaded from the ZAMS file stops with
/// `'set_rsp2_flag true requires mlt_vc'` (`star/private/set_flags.f90:
/// 379-388`): `have_mlt_vc` is set only by a `.mod` file's type bit or after
/// a step (`star/private/read_model.f90:348`, `evolve.f90:698`).
#[test]
fn test_change_rsp2_flag_on_zams_load_without_mlt_vc_is_an_error() {
    let err = rsp2_remesh_model(
        "&star_job\n   change_v_flag = .true.\n   new_v_flag = .true.\n   \
         change_RSP2_flag = .true.\n   new_RSP2_flag = .true.\n/\n",
        "no_vc",
    )
    .expect_err("RSP2 on a ZAMS load needs mlt_vc");
    assert!(format!("{err:?}").contains("requires mlt_vc"), "{err:?}");
}

/// `set_RSP2_flag` with `RSP2_remesh_when_load` remeshes and then redoes
/// `set_vars` (`star/private/set_flags.f90:410-418`), whose
/// `reset_starting_vectors` and `set_basic_vars` latch give every cell
/// `rho_start = rho` on the new mesh (`star/private/hydro_vars.f90:80,
/// 719-723`). Without that `set_vars`, `rho_start` keeps the `-1d99` marker
/// that `remesh_for_rsp2` leaves. The model is marked as having `mlt_vc`, as
/// after a step (`evolve.f90:698`), so `w` starts from it (`:379-383`).
#[test]
fn test_rsp2_remesh_when_load_redoes_set_vars_so_rho_start_is_rho() {
    use spyres_star::state::star_lib_ext::star_set_rsp2_flag;

    let mut model = rsp2_remesh_model(
        "&star_job\n   change_v_flag = .true.\n   new_v_flag = .true.\n/\n",
        "vc",
    )
    .expect("init ZAMS model");
    model.aux.have_mlt_vc = true;
    star_set_rsp2_flag(&mut model, true).expect("set_RSP2_flag with remesh");
    assert!(model.controls.rsp2_flag);
    assert_eq!(model.nz, 80);
    for k in 0..model.nz {
        assert_eq!(
            model.aux.rho_start[k].to_bits(),
            model.rho[k].to_bits(),
            "rho_start at cell {k}"
        );
    }
}
