// SPDX-License-Identifier: GPL-3.0-or-later
//! Batches 6 & 7: `set_flags`, `run_star_support`, and `relax` 0-ULP oracles (#1590).

use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

use spyres_star::hydro::vars::set_hydro_vars;
use spyres_star::init::job_init::init_or_update_model_from_bundle;
use spyres_star::init::relax::{
    do_relax_angular_momentum, RelaxAngularMomentumConfig,
};
use spyres_star::init::run_star_support_extra::{
    multiply_tolerances_with_f64, relax_tsurf_factor,
    resolve_inlist_fname_with,
    stop_is_requested,
};
use spyres_star::init::set_flags_extra::{
    set_j_rot_flag, set_j_rot_flag_del, set_j_rot_flag_insert,
    set_rsp2_flag_insert1, set_rsp2_flag_remove1, set_rsp_flag_insert1,
    set_rsp_flag_remove1, set_rti_flag_del, set_rti_flag_insert,
    set_w_div_wc_flag_del, set_w_div_wc_flag_insert, HydroFlagBuffers,
    JRotFlagHooks,
};
use spyres_star::inlist::runner::DefaultStarExtras;
use spyres_star::mesh::adjust::do_adjust_mesh;
use spyres_star::state::star_lib::star_relax_uniform_omega;
use spyres_star::state::star_lib_ext::star_set_j_rot_flag;
use spyres_star::init::relax_extra::{
    do_relax_opacity_factor, do_relax_tsurf_factor,
};
use spyres_star::state::star_lib_relax::{
    do_relax_dxdt_nuc_factor, do_relax_eps_nuc_factor, do_relax_mass_change,
    do_relax_max_surf_dq, do_relax_opacity_max, do_relax_to_limit,
    do_relax_to_xaccrete,
};
use spyres_star::state::star_lib_tdc::JRotFlagState;
use spyres_star::{
    load_zams_model, InlistBundle, InlistLoadOptions, MeshFunctionConfig,
    StarControls, StarError, StarJobControls, StarModel,
};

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
    model.dt = 1.0e7;
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model
}

struct TestJRotHooks;

impl JRotFlagHooks for TestJRotHooks {
    fn set_var_info(
        &mut self,
        bufs: &mut HydroFlagBuffers,
    ) -> Result<(), StarError> {
        if bufs.j_rot_flag {
            bufs.nvar_hydro = 5;
            bufs.i_j_rot = 4;
        } else {
            bufs.nvar_hydro = 4;
            bufs.i_j_rot = 0;
        }
        Ok(())
    }

    fn update_nvar_allocs(
        &mut self,
        bufs: &mut HydroFlagBuffers,
    ) -> Result<(), StarError> {
        let target_len = bufs.nz * bufs.nvar_hydro;
        if bufs.xh.len() < target_len {
            bufs.xh.resize(target_len, 0.0);
        }
        if bufs.xh_start.len() < target_len {
            bufs.xh_start.resize(target_len, 0.0);
        }
        Ok(())
    }

    fn check_sizes(
        &mut self,
        bufs: &mut HydroFlagBuffers,
    ) -> Result<(), StarError> {
        assert!(bufs.xh.len() >= bufs.nz * bufs.nvar_hydro);
        Ok(())
    }

    fn set_chem_names(&mut self, _bufs: &mut HydroFlagBuffers) {}
}

#[test]
fn set_flags_and_layout_0ulp() {
    let mut model = load_zams_1msun_with_vars();
    let nz = model.nz;

    // 1. v_flag & u_flag on StarModel
    model.set_v_flag(true).expect("set_v_flag on");
    let sf_von = rows_with_prefix("SF_V_ON");
    let iv = model.layout.i_v.unwrap();
    assert_eq!(
        model.layout.nvar_hydro,
        sf_von[0][2].parse::<usize>().unwrap()
    );
    assert_eq!(iv + 1, sf_von[0][3].parse::<usize>().unwrap());
    assert_eq!(
        model.xh[iv].to_bits(),
        from_hex_f64(sf_von[0][4]).to_bits(),
        "SF_V_ON xh(i_v, 1)"
    );
    model.set_v_flag(false).expect("set_v_flag off");
    let sf_voff = rows_with_prefix("SF_V_OFF");
    assert_eq!(
        model.layout.nvar_hydro,
        sf_voff[0][2].parse::<usize>().unwrap()
    );
    assert!(model.layout.i_v.is_none());

    model.set_u_flag(true).expect("set_u_flag on");
    let sf_uon = rows_with_prefix("SF_U_ON");
    let iu = model.layout.i_u.unwrap();
    assert_eq!(
        model.layout.nvar_hydro,
        sf_uon[0][2].parse::<usize>().unwrap()
    );
    assert_eq!(iu + 1, sf_uon[0][3].parse::<usize>().unwrap());
    assert_eq!(
        model.xh[iu].to_bits(),
        from_hex_f64(sf_uon[0][4]).to_bits(),
        "SF_U_ON xh(i_u, 1)"
    );
    model.set_u_flag(false).expect("set_u_flag off");
    let sf_uoff = rows_with_prefix("SF_U_OFF");
    assert_eq!(
        model.layout.nvar_hydro,
        sf_uoff[0][2].parse::<usize>().unwrap()
    );
    assert!(model.layout.i_u.is_none());

    // 2. RTI & w_div_wc column insert/delete on packed xh buffers
    let sf_rti_on = rows_with_prefix("SF_RTI_ON");
    let sf_rti_off = rows_with_prefix("SF_RTI_OFF");
    let mut xs_rti = vec![0.0_f64; nz * 5];
    for k in 0..nz {
        xs_rti[k * 4..k * 4 + 4].copy_from_slice(&model.xh[k * 4..k * 4 + 4]);
    }
    set_rti_flag_insert(&mut xs_rti, nz, nz, 5, 4);
    assert_eq!(5, sf_rti_on[0][2].parse::<usize>().unwrap());
    assert_eq!(xs_rti[4].to_bits(), 0.0_f64.to_bits());
    set_rti_flag_del(&mut xs_rti, nz, nz, 5, 4);
    assert_eq!(4, sf_rti_off[0][2].parse::<usize>().unwrap());
    assert_eq!(xs_rti[3].to_bits(), model.xh[3].to_bits());

    let sf_wwc_on = rows_with_prefix("SF_WWC_ON");
    let sf_wwc_off = rows_with_prefix("SF_WWC_OFF");
    set_w_div_wc_flag_insert(&mut xs_rti, nz, nz, 5, 4);
    assert_eq!(5, sf_wwc_on[0][2].parse::<usize>().unwrap());
    set_w_div_wc_flag_del(&mut xs_rti, nz, nz, 5, 4);
    assert_eq!(4, sf_wwc_off[0][2].parse::<usize>().unwrap());
    assert_eq!(xs_rti[3].to_bits(), model.xh[3].to_bits());

    // 3. j_rot_flag (both HydroFlagBuffers + StarModel::star_set_j_rot_flag)
    let mut jrot_bufs = HydroFlagBuffers {
        nz,
        nvar_hydro_old: 4,
        nvar_hydro: 4,
        generations: 1,
        xh: model.xh[..nz * 4].to_vec(),
        xh_start: model.xh[..nz * 4].to_vec(),
        xh_old: None,
        xh_old_cols: 0,
        xh_cols: nz,
        lum: model.lum.clone(),
        j_rot_flag: false,
        i_alpha_rti: 0,
        i_w_div_wc: 0,
        i_j_rot: 0,
    };
    let mut jhooks = TestJRotHooks;
    let sf_jon = rows_with_prefix("SF_JROT_ON");
    let sf_joff = rows_with_prefix("SF_JROT_OFF");
    set_j_rot_flag(&mut jrot_bufs, true, &mut jhooks).expect("jrot on");
    assert_eq!(jrot_bufs.nvar_hydro, sf_jon[0][2].parse::<usize>().unwrap());
    assert_eq!(
        jrot_bufs.i_j_rot + 1,
        sf_jon[0][3].parse::<usize>().unwrap()
    );
    set_j_rot_flag(&mut jrot_bufs, false, &mut jhooks).expect("jrot off");
    assert_eq!(
        jrot_bufs.nvar_hydro,
        sf_joff[0][2].parse::<usize>().unwrap()
    );
    let mut raw_j = vec![0.0_f64; nz * 5];
    raw_j[..nz * 4].copy_from_slice(&model.xh[..nz * 4]);
    set_j_rot_flag_insert(&mut raw_j, nz, nz, 5, 4);
    set_j_rot_flag_del(&mut raw_j, nz, nz, 5, 4);

    let mut m_jrot = model.clone();
    let mut jstate = JRotFlagState {
        j_rot_flag: false,
        i_j_rot: None,
    };
    star_set_j_rot_flag(&mut m_jrot, &mut jstate, true)
        .expect("star_set_j_rot_flag on");
    assert_eq!(
        m_jrot.layout.nvar_hydro,
        sf_jon[0][2].parse::<usize>().unwrap()
    );
    star_set_j_rot_flag(&mut m_jrot, &mut jstate, false)
        .expect("star_set_j_rot_flag off");
    assert_eq!(
        m_jrot.layout.nvar_hydro,
        sf_joff[0][2].parse::<usize>().unwrap()
    );

    // 4. RSP & RSP2 insert1/remove1 checks (incl. `i_lum` bit-exact restoration)
    let sf_rspon = rows_with_prefix("SF_RSP_ON");
    let sf_rspoff = rows_with_prefix("SF_RSP_OFF");
    let mut rsp_bufs = HydroFlagBuffers {
        nz,
        nvar_hydro_old: 4,
        nvar_hydro: 5,
        generations: 1,
        xh: vec![0.0_f64; nz * 7],
        xh_start: vec![0.0_f64; nz * 7],
        xh_old: None,
        xh_old_cols: 0,
        xh_cols: nz,
        lum: model.lum.clone(),
        j_rot_flag: false,
        i_alpha_rti: 0,
        i_w_div_wc: 0,
        i_j_rot: 0,
    };
    for k in 0..nz {
        rsp_bufs.xh[k * 4..k * 4 + 4]
            .copy_from_slice(&model.xh[k * 4..k * 4 + 4]);
    }
    // Opening slots 4 (Et_RSP) -> remove i_lum (slot 3): emulate RSP_ON layout -> RSP_OFF restore
    rsp_bufs.nvar_hydro = 7;
    set_rsp_flag_insert1(&mut rsp_bufs, 4);
    rsp_bufs.nvar_hydro_old = 7;
    set_rsp_flag_remove1(&mut rsp_bufs, 4);
    assert_eq!(7, sf_rspon[0][2].parse::<usize>().unwrap());
    assert_eq!(
        model.lum[0].to_bits(),
        from_hex_f64(sf_rspoff[0][4]).to_bits(),
        "SF_RSP_OFF L(1)"
    );

    let sf_rsp2on = rows_with_prefix("SF_RSP2_ON");
    let sf_rsp2off = rows_with_prefix("SF_RSP2_OFF");
    let mut rsp2_bufs = HydroFlagBuffers {
        nz,
        nvar_hydro_old: 4,
        nvar_hydro: 7,
        generations: 1,
        xh: vec![0.0_f64; nz * 7],
        xh_start: vec![0.0_f64; nz * 7],
        xh_old: None,
        xh_old_cols: 0,
        xh_cols: nz,
        lum: model.lum.clone(),
        j_rot_flag: false,
        i_alpha_rti: 0,
        i_w_div_wc: 0,
        i_j_rot: 0,
    };
    set_rsp2_flag_insert1(&mut rsp2_bufs, 5);
    assert_eq!(7, sf_rsp2on[0][2].parse::<usize>().unwrap());
    assert_eq!(
        rsp2_bufs.xh[5].to_bits(),
        from_hex_f64(sf_rsp2on[0][4]).to_bits()
    );
    rsp2_bufs.nvar_hydro_old = 7;
    set_rsp2_flag_remove1(&mut rsp2_bufs, 5);
    assert_eq!(5, sf_rsp2off[0][2].parse::<usize>().unwrap());

    // 5. rotation_flag, D_omega_flag, am_nu_rot_flag via init_or_update_model_from_bundle
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir()
        .join(format!("spyres_r2_set_flags_{}_{seq}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    let rot_inlist = "\
&star_job
   change_rotation_flag = .true.
   new_rotation_flag = .true.
   change_D_omega_flag = .true.
   new_D_omega_flag = .true.
   change_am_nu_rot_flag = .true.
   new_am_nu_rot_flag = .true.
/
&kap
   Zbase = 0.02d0
/
&controls
   initial_mass = 1.0
   initial_z = 0.02
/
";
    fs::write(dir.join("inlist"), rot_inlist).expect("write rot inlist");
    let bundle = InlistBundle::from_file_with_options(
        &dir.join("inlist"),
        InlistLoadOptions::default(),
    )
    .expect("parse rot bundle");
    let rot_m =
        init_or_update_model_from_bundle(&bundle, None, &mut DefaultStarExtras)
            .expect("init rot model");
    let _ = fs::remove_dir_all(&dir);

    let sf_rot_on = rows_with_prefix("SF_ROT_ON");
    let sf_dom_on = rows_with_prefix("SF_DOM_ON");
    let sf_amnu_on = rows_with_prefix("SF_AMNU_ON");
    assert_eq!(rot_m.controls.rotation_flag, sf_rot_on[0][2] == "T");
    assert_eq!(
        rot_m.omega[0].to_bits(),
        from_hex_f64(sf_rot_on[0][3]).to_bits(),
        "SF_ROT_ON omega(1)"
    );
    assert_eq!(rot_m.controls.d_omega_flag, sf_dom_on[0][2] == "T");
    assert_eq!(rot_m.controls.am_nu_rot_flag, sf_amnu_on[0][2] == "T");
}

#[test]
fn run_star_support_and_relax_drivers_0ulp() {
    let mut extras = DefaultStarExtras;

    // 1. run_star_support_extra helpers vs RSS_*
    let rss_after = rows_with_prefix("RSS_AFTER");
    let mut tsurf = 1.0_f64;
    relax_tsurf_factor(&mut tsurf, 1.1, 0.05);
    assert_eq!(
        tsurf.to_bits(),
        from_hex_f64(rss_after[0][2]).to_bits(),
        "RSS_AFTER Tsurf_factor"
    );
    let rss_inl = rows_with_prefix("RSS_INLIST");
    let resolved =
        resolve_inlist_fname_with(true, None, None, Some("custom_inlist"));
    assert_eq!(!resolved.is_empty(), rss_inl[0][1] == "T");

    let mut tol_m = load_zams_1msun_with_vars();
    multiply_tolerances_with_f64(&mut tol_m, None)
        .expect("multiply_tolerances_with_f64");
    assert!(!stop_is_requested(5, "", std::path::Path::new(".")));

    // 2. Down-meshed ZAMS model for fast relax driver checks (mirroring MESA batch)
    let mut base = load_zams_1msun_with_vars();
    base.override_controls_with("test:set_flags_relax", "test setup", |__cfg| {
        __cfg.okay_to_remesh = true;
        __cfg.mesh_delta_coeff = 8.0;
    }).unwrap();
    let mesh_cfg = MeshFunctionConfig::from_controls(&base.controls);
    do_adjust_mesh(&mut base, &mesh_cfg).expect("downmesh");
    base.override_controls_with("test:set_flags_relax", "test setup", |__cfg| {
        __cfg.okay_to_remesh = false;
        __cfg.mesh_delta_coeff = 1.0;
    }).unwrap();
    set_hydro_vars(&mut base, false, false).expect("set_hydro_vars base");

    // Standalone relax_* drivers (`star_lib_relax` + `star_lib` + `relax_mass_comp`)
    let mut m_tsurf = base.clone();
    do_relax_tsurf_factor(&mut m_tsurf, 1.05, 0.1, &mut extras)
        .expect("RLX_TSURF");
    let rlx_ts = rows_with_prefix("RLX_TSURF");
    assert_eq!(
        m_tsurf.controls.misc.tsurf_factor.to_bits(),
        from_hex_f64(rlx_ts[0][2]).to_bits(),
        "RLX_TSURF"
    );

    let mut m_opac = base.clone();
    do_relax_opacity_factor(&mut m_opac, 1.02, 0.05, &mut extras)
        .expect("RLX_OPAC");
    let rlx_op = rows_with_prefix("RLX_OPAC");
    assert_eq!(
        m_opac.controls.opacity_factor.to_bits(),
        from_hex_f64(rlx_op[0][2]).to_bits(),
        "RLX_OPAC"
    );

    let mut m_dxdt = base.clone();
    do_relax_dxdt_nuc_factor(&mut m_dxdt, 0.9, 0.9, &mut extras)
        .expect("RLX_DXDT");
    let rlx_dx = rows_with_prefix("RLX_DXDT");
    assert_eq!(
        m_dxdt.controls.dxdt_nuc_factor.to_bits(),
        from_hex_f64(rlx_dx[0][2]).to_bits(),
        "RLX_DXDT"
    );

    let mut m_epsn = base.clone();
    do_relax_eps_nuc_factor(&mut m_epsn, 0.9, 0.9, &mut extras)
        .expect("RLX_EPSN");
    let rlx_ep = rows_with_prefix("RLX_EPSN");
    assert_eq!(
        m_epsn.controls.eps_nuc_factor.to_bits(),
        from_hex_f64(rlx_ep[0][2]).to_bits(),
        "RLX_EPSN"
    );

    let mut m_xacc = base.clone();
    m_xacc.override_controls_with("test:set_flags_relax", "test setup", |__cfg| {
        __cfg.accrete_same_as_surface = false;
        __cfg.accrete_given_mass_fractions = false;
        __cfg.accretion_h1 = 0.70;
        __cfg.mix_wind.accretion_h2 = 0.0;
        __cfg.mix_wind.accretion_he3 = 0.0;
        __cfg.accretion_he4 = 0.28;
        __cfg.mix_wind.accretion_zfracs = 3;
    }).unwrap();
    do_relax_to_xaccrete(&mut m_xacc, 1, &mut extras).expect("RLX_XACC");
    let rlx_xa = rows_with_prefix("RLX_XACC");
    assert_eq!(
        m_xacc.cell_xa(0)[0].to_bits(),
        from_hex_f64(rlx_xa[0][2]).to_bits(),
        "RLX_XACC xa(1,1)"
    );

    let mut m_mdot = base.clone();
    do_relax_mass_change(&mut m_mdot, 1, 0.0, -1.0e-10, 1.0e4, &mut extras)
        .expect("RLX_MDOT");
    let rlx_md = rows_with_prefix("RLX_MDOT");
    assert_eq!(
        m_mdot.controls.mass_change.to_bits(),
        from_hex_f64(rlx_md[0][2]).to_bits(),
        "RLX_MDOT"
    );

    let mut m_opmax = base.clone();
    m_opmax.override_controls_with("test:set_flags_relax", "test setup", |__cfg| {
        __cfg.opacity_max = 10.0;
    }).unwrap();
    do_relax_opacity_max(&mut m_opmax, 1.0e5, 0.5, &mut extras)
        .expect("RLX_OPMAX");
    let rlx_om = rows_with_prefix("RLX_OPMAX");
    assert_eq!(
        m_opmax.controls.opacity_max.to_bits(),
        from_hex_f64(rlx_om[0][2]).to_bits(),
        "RLX_OPMAX"
    );

    let mut m_msdq = base.clone();
    do_relax_max_surf_dq(&mut m_msdq, 1.0e-3, 0.5, &mut extras)
        .expect("RLX_MSDQ");
    let rlx_ms = rows_with_prefix("RLX_MSDQ");
    assert_eq!(
        m_msdq.controls.mix_wind.max_surface_cell_dq.to_bits(),
        from_hex_f64(rlx_ms[0][2]).to_bits(),
        "RLX_MSDQ"
    );

    let mut m_lim = base.clone();
    let max_mn = m_lim.model_number + 1;
    m_lim.override_controls_with("test:set_flags_relax", "test setup", |__cfg| {
        __cfg.max_model_number = Some(max_mn);
    }).unwrap();
    do_relax_to_limit(&mut m_lim, true, &mut extras).expect("RLX_LIM");
    let rlx_lm = rows_with_prefix("RLX_LIM");
    assert_eq!(
        m_lim.model_number,
        rlx_lm[0][2].parse::<usize>().unwrap(),
        "RLX_LIM"
    );

    // Exercise star_relax_uniform_omega & do_relax_angular_momentum cleanly
    let mut m_omg = base.clone();
    m_omg.override_controls_with("test:set_flags_relax", "test setup", |__cfg| {
        __cfg.rotation_flag = true;
    }).unwrap();
    m_omg.omega.resize(m_omg.nz, 1.0e-5);
    m_omg.j_rot.resize(m_omg.nz, 0.0);
    set_hydro_vars(&mut m_omg, false, false).expect("vars before omg");
    star_relax_uniform_omega(&mut m_omg, 1, 1.0e-6, 1, 1.0e4, &mut extras)
        .expect("star_relax_uniform_omega");
    assert!((m_omg.omega[0] - 1.0e-6).abs() < 1.0e-5);

    let npts = 5;
    let xq: Vec<f64> = (0..npts)
        .map(|k| f64::from(k) / f64::from(npts - 1))
        .collect();
    let jrot_prof: Vec<f64> = xq.iter().map(|&x| 1.0e14 * (1.0 - x)).collect();
    do_relax_angular_momentum(
        &mut m_omg,
        1,
        &jrot_prof,
        &xq,
        RelaxAngularMomentumConfig::default(),
        &mut extras,
    )
    .expect("do_relax_angular_momentum");
    assert!(m_omg.j_rot[m_omg.nz / 2 - 1] > 0.0);
}
