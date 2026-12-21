// SPDX-License-Identifier: GPL-3.0-or-later
//! Batch 5: `remove_shells` (`remove_center` & `remove_surface`) 0-ULP oracles (#1590).

use spyres_chem::NuclideCatalog;
use spyres_const::LN10;
use spyres_star::hydro::vars::set_hydro_vars;
use spyres_star::init::remove_shells_extra::{
    do_limit_center_log_p, do_remove_center_at_cell_k,
    do_remove_center_at_inner_max_abs_v, do_remove_center_by_c12_o16,
    do_remove_center_by_he4, do_remove_center_by_infall_kms,
    do_remove_center_by_log_rho, do_remove_center_by_mass_gm,
    do_remove_center_by_radius_cm, do_remove_center_by_si28,
    do_remove_center_by_ye, do_remove_center_to_reduce_co56_ni56,
    do_remove_fe_core_at_k, do_remove_surface_at_he_core_boundary,
    do_remove_surface_by_density, do_remove_surface_by_mass_gm,
    do_remove_surface_by_optical_depth, do_remove_surface_by_pressure,
    do_remove_surface_by_q, do_remove_surface_by_radius_cm,
    do_remove_surface_by_v_surf_div_cs,
    do_remove_surface_by_v_surf_div_v_escape, do_remove_surface_by_v_surf_km_s,
    do_zero_inner_v_by_mass_gm,
};
use spyres_star::inlist::runner::DefaultStarExtras;
use spyres_star::mesh::remove_center::{
    do_remove_center_by_entropy, do_remove_center_by_temperature,
    do_remove_fallback, do_remove_inner_fraction_q,
};
use spyres_star::mesh::remove_surface_cut::{
    do_relax_to_star_cut, remove_surface_at_cell_k,
};
use spyres_star::micro::micro::change_model_network_with_adjust;
use spyres_star::{load_zams_model, StarControls, StarJobControls, StarModel};

const ORACLE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/star_init_r2_oracles/mesa_26_4_1_star_init_r2_oracles.tsv"
));

use super::from_hex_f64;

fn rows_with_prefix(prefix: &str) -> Vec<Vec<&'static str>> {
    super::rows_with_prefix_in(ORACLE_TSV, prefix)
}

fn load_zams_1msun_with_vars() -> StarModel {
    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load 1 Msun ZAMS");
    model.override_controls_with("test:remove_shells", "test setup", |__cfg| {
        __cfg.okay_to_remesh = false;
    }).unwrap();
    model.dt = 1.0e7;
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model
}

fn check_rc_nz_m(prefix: &str, model: &StarModel) {
    let rows = rows_with_prefix(prefix);
    assert_eq!(rows.len(), 1, "expected 1 row for {prefix}");
    assert_eq!(rows[0][1].parse::<i32>().unwrap(), 0, "{prefix} ierr");
    assert_eq!(
        model.nz,
        rows[0][2].parse::<usize>().unwrap(),
        "{prefix} nz"
    );
    assert_eq!(
        model.m_center.to_bits(),
        from_hex_f64(rows[0][3]).to_bits(),
        "{prefix} M_center"
    );
}

#[test]
fn remove_center_cases_0ulp() {
    let mut extras = DefaultStarExtras;

    // 1. Basic center excision methods on 1.0 Msun ZAMS
    let mut m1 = load_zams_1msun_with_vars();
    let nz_pre = m1.nz;
    do_remove_center_at_cell_k(&mut m1, nz_pre - 5, &mut extras).expect("RC_K");
    let rck = rows_with_prefix("RC_K");
    assert_eq!(rck[0][1].parse::<i32>().unwrap(), 0);
    assert_eq!(m1.nz, rck[0][2].parse::<usize>().unwrap(), "RC_K nz");
    assert_eq!(
        m1.m_center.to_bits(),
        from_hex_f64(rck[0][3]).to_bits(),
        "RC_K M_center"
    );
    assert_eq!(
        m1.r_center.to_bits(),
        from_hex_f64(rck[0][4]).to_bits(),
        "RC_K R_center"
    );

    do_remove_inner_fraction_q(&mut m1, 0.90, &mut extras).expect("RC_Q");
    let rcq = rows_with_prefix("RC_Q");
    assert_eq!(rcq[0][1].parse::<i32>().unwrap(), 0);
    assert_eq!(m1.nz, rcq[0][2].parse::<usize>().unwrap(), "RC_Q nz");
    assert_eq!(
        m1.xmstar.to_bits(),
        from_hex_f64(rcq[0][3]).to_bits(),
        "RC_Q xmstar"
    );

    let t_cut = m1.t[m1.nz - 6];
    do_remove_center_by_temperature(&mut m1, t_cut, &mut extras).expect("RC_T");
    check_rc_nz_m("RC_T", &m1);

    do_remove_center_by_entropy(&mut m1, 20.0, &mut extras).expect("RC_S");
    check_rc_nz_m("RC_S", &m1);

    do_remove_center_by_he4(&mut m1, 0.25, &mut extras).expect("RC_HE4");
    check_rc_nz_m("RC_HE4", &m1);

    let log_rho_cut = m1.lnd[m1.nz - 4] / LN10;
    do_remove_center_by_log_rho(&mut m1, log_rho_cut, &mut extras)
        .expect("RC_RHO");
    check_rc_nz_m("RC_RHO", &m1);

    let log_p_cut = m1.ln_peos[m1.nz - 4] / LN10;
    do_limit_center_log_p(&mut m1, log_p_cut, &mut extras).expect("RC_LOGP");
    check_rc_nz_m("RC_LOGP", &m1);

    do_remove_center_by_ye(&mut m1, 0.90, &mut extras).expect("RC_YE");
    check_rc_nz_m("RC_YE", &m1);

    let r_cut = m1.r[m1.nz - 4];
    do_remove_center_by_radius_cm(&mut m1, r_cut, &mut extras).expect("RC_RCM");
    check_rc_nz_m("RC_RCM", &m1);

    let m_cut = m1.m[m1.nz - 4];
    do_remove_center_by_mass_gm(&mut m1, m_cut, &mut extras).expect("RC_MGM");
    check_rc_nz_m("RC_MGM", &m1);

    // 2. Velocity & fallback center excision
    let mut m2 = load_zams_1msun_with_vars();
    m2.set_v_flag(true).expect("set_v_flag");
    let nz2 = m2.nz;
    let nvar2 = m2.layout.nvar_hydro;
    let iv2 = m2.layout.i_v.unwrap();
    for k in 0..nz2 {
        let vk = -1.0e5 * ((k + 1) as f64);
        m2.v[k] = vk;
        m2.xh[k * nvar2 + iv2] = vk;
    }
    m2.v[nz2 - 5] = -5.0e8;
    m2.xh[(nz2 - 5) * nvar2 + iv2] = -5.0e8;
    do_remove_center_at_inner_max_abs_v(&mut m2, &mut extras).expect("RC_VMAX");
    let rc_vmax = rows_with_prefix("RC_VMAX");
    assert_eq!(m2.nz, rc_vmax[0][2].parse::<usize>().unwrap(), "RC_VMAX nz");
    assert_eq!(
        m2.v_center.to_bits(),
        from_hex_f64(rc_vmax[0][3]).to_bits(),
        "RC_VMAX v_center"
    );

    do_remove_center_by_infall_kms(&mut m2, 10.0, &mut extras)
        .expect("RC_INFALL");
    let rc_inf = rows_with_prefix("RC_INFALL");
    assert_eq!(
        m2.nz,
        rc_inf[0][2].parse::<usize>().unwrap(),
        "RC_INFALL nz"
    );
    assert_eq!(
        m2.v_center.to_bits(),
        from_hex_f64(rc_inf[0][3]).to_bits(),
        "RC_INFALL v_center"
    );

    let m_zero = m2.m[m2.nz - 3];
    do_zero_inner_v_by_mass_gm(&mut m2, m_zero);
    let rc_zv = rows_with_prefix("RC_ZEROV");
    assert_eq!(
        m2.v[m2.nz - 1].to_bits(),
        from_hex_f64(rc_zv[0][2]).to_bits(),
        "RC_ZEROV v(nz)"
    );

    m2.override_job_with("test:remove_shells", "test setup", |__cfg| {
        __cfg.fallback_check_total_energy = false;
        __cfg.remove_fallback_speed_limit = 0.5;
    }).unwrap();
    let nz2b = m2.nz;
    for k in (nz2b - 3)..nz2b {
        m2.v[k] = -2.0 * m2.csound[k];
    }
    do_remove_fallback(&mut m2, &mut extras).expect("RC_FB_SPD");
    check_rc_nz_m("RC_FB_SPD", &m2);

    m2.override_job_with("test:remove_shells", "test setup", |__cfg| {
        __cfg.fallback_check_total_energy = true;
    }).unwrap();
    let nz2c = m2.nz;
    for k in (nz2c - 2)..nz2c {
        m2.energy[k] = 1.0e10;
        m2.v[k] = 0.0;
    }
    do_remove_fallback(&mut m2, &mut extras).expect("RC_FB_E");
    check_rc_nz_m("RC_FB_E", &m2);

    // 3. Heavy-isotope center excision (`approx21_plus_co56.net`)
    let mut m3 = load_zams_1msun_with_vars();
    change_model_network_with_adjust(
        &mut m3,
        "approx21_plus_co56.net",
        None,
        true,
    )
    .expect("change_net approx21_plus_co56");
    let cat = NuclideCatalog::builtin_ref();
    let sc12 = m3.net_iso[cat.get_nuclide_index("c12").unwrap()].unwrap();
    let so16 = m3.net_iso[cat.get_nuclide_index("o16").unwrap()].unwrap();
    let ssi28 = m3.net_iso[cat.get_nuclide_index("si28").unwrap()].unwrap();
    let sco56 = m3.net_iso[cat.get_nuclide_index("co56").unwrap()].unwrap();
    let sni56 = m3.net_iso[cat.get_nuclide_index("ni56").unwrap()].unwrap();

    let nz3 = m3.nz;
    for k in (nz3 - 6)..nz3 {
        m3.cell_xa_mut(k)[sc12] = 0.3;
        m3.cell_xa_mut(k)[so16] = 0.3;
    }
    do_remove_center_by_c12_o16(&mut m3, 0.5, &mut extras).expect("RC_C12O16");
    let rc_co = rows_with_prefix("RC_C12O16");
    assert_eq!(m3.nz, rc_co[0][2].parse::<usize>().unwrap(), "RC_C12O16 nz");

    let nz3b = m3.nz;
    for k in (nz3b - 5)..nz3b {
        m3.cell_xa_mut(k)[ssi28] = 0.5;
    }
    do_remove_center_by_si28(&mut m3, 0.4, &mut extras).expect("RC_SI28");
    let rc_si = rows_with_prefix("RC_SI28");
    assert_eq!(m3.nz, rc_si[0][2].parse::<usize>().unwrap(), "RC_SI28 nz");

    let nz3c = m3.nz;
    for k in (nz3c - 4)..nz3c {
        m3.cell_xa_mut(k)[sco56] = 0.2;
        m3.cell_xa_mut(k)[sni56] = 0.2;
    }
    let res_coni =
        do_remove_center_to_reduce_co56_ni56(&mut m3, 0.3, &mut extras);
    let rc_cn = rows_with_prefix("RC_CONI");
    assert_eq!(rc_cn[0][1].parse::<i32>().unwrap(), -1);
    assert!(
        res_coni.is_err(),
        "RC_CONI expected Err for 0.3 Msun > available"
    );
    assert_eq!(m3.nz, rc_cn[0][2].parse::<usize>().unwrap(), "RC_CONI nz");

    let fe_k0 = m3.nz - 3;
    do_remove_fe_core_at_k(&mut m3, Some(fe_k0), &mut extras).expect("RC_FE");
    let rc_fe = rows_with_prefix("RC_FE");
    assert_eq!(m3.nz, rc_fe[0][2].parse::<usize>().unwrap(), "RC_FE nz");
}

fn check_rs_nz_mstar(prefix: &str, model: &StarModel) {
    let rows = rows_with_prefix(prefix);
    assert_eq!(rows.len(), 1, "expected 1 row for {prefix}");
    assert_eq!(rows[0][1].parse::<i32>().unwrap(), 0, "{prefix} ierr");
    assert_eq!(
        model.nz,
        rows[0][2].parse::<usize>().unwrap(),
        "{prefix} nz"
    );
    assert_eq!(
        model.mstar.to_bits(),
        from_hex_f64(rows[0][3]).to_bits(),
        "{prefix} mstar"
    );
}

#[test]
fn remove_surface_cases_0ulp() {
    let mut extras = DefaultStarExtras;
    let mut m = load_zams_1msun_with_vars();

    remove_surface_at_cell_k(&mut m, 5, None, &mut extras).expect("RS_K");
    check_rs_nz_mstar("RS_K", &m);

    do_remove_surface_by_q(&mut m, 0.99, None, &mut extras).expect("RS_Q");
    check_rs_nz_mstar("RS_Q", &m);

    let m_cut = m.m[3];
    do_remove_surface_by_mass_gm(&mut m, m_cut, None, &mut extras)
        .expect("RS_MGM");
    check_rs_nz_mstar("RS_MGM", &m);

    let r_cut = m.r[3];
    do_remove_surface_by_radius_cm(&mut m, r_cut, None, &mut extras)
        .expect("RS_RCM");
    check_rs_nz_mstar("RS_RCM", &m);

    let p_cut = m.peos[3];
    do_remove_surface_by_pressure(&mut m, p_cut, None, &mut extras)
        .expect("RS_P");
    check_rs_nz_mstar("RS_P", &m);

    let tau_cut = m.tau[3];
    do_remove_surface_by_optical_depth(&mut m, tau_cut, None, &mut extras)
        .expect("RS_TAU");
    check_rs_nz_mstar("RS_TAU", &m);

    do_remove_surface_by_density(&mut m, 1.0e10, None, &mut extras)
        .expect("RS_RHO");
    check_rs_nz_mstar("RS_RHO", &m);

    let ih1 = NuclideCatalog::builtin_ref()
        .get_nuclide_index("h1")
        .unwrap();
    let sh1 = m.net_iso[ih1].unwrap();
    for k in 0..3 {
        m.cell_xa_mut(k)[sh1] = 0.01;
    }
    set_hydro_vars(&mut m, false, false).expect("set_hydro_vars RS_HE");
    do_remove_surface_at_he_core_boundary(&mut m, 0.1, None, &mut extras)
        .expect("RS_HE");
    check_rs_nz_mstar("RS_HE", &m);

    // Velocity-based surface removal
    m.set_v_flag(true).expect("set_v_flag surf");
    m.v[..3].fill(1.0e9);
    do_remove_surface_by_v_surf_km_s(&mut m, 100.0, None, &mut extras)
        .expect("RS_VKMS");
    let rs_vk = rows_with_prefix("RS_VKMS");
    assert_eq!(m.nz, rs_vk[0][2].parse::<usize>().unwrap(), "RS_VKMS nz");

    for k in 0..2 {
        m.v[k] = 10.0 * m.csound[k];
    }
    do_remove_surface_by_v_surf_div_cs(&mut m, 2.0, None, &mut extras)
        .expect("RS_VCS");
    let rs_vc = rows_with_prefix("RS_VCS");
    assert_eq!(m.nz, rs_vc[0][2].parse::<usize>().unwrap(), "RS_VCS nz");

    m.v[..2].fill(1.0e10);
    do_remove_surface_by_v_surf_div_v_escape(
        &mut m,
        0.5,
        0.0,
        1.0,
        None,
        &mut extras,
    )
    .expect("RS_VESC");
    let rs_ve = rows_with_prefix("RS_VESC");
    assert_eq!(m.nz, rs_ve[0][2].parse::<usize>().unwrap(), "RS_VESC nz");

    m.override_job_with("test:remove_shells", "test setup", |__cfg| {
        __cfg.num_steps_to_relax_composition = 2;
    }).unwrap();
    do_relax_to_star_cut(&mut m, 10, false, false, true, None, &mut extras)
        .expect("RS_CUT");
    check_rs_nz_mstar("RS_CUT", &m);
}
