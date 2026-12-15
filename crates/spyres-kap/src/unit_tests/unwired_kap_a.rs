use std::fs;
use std::io::BufReader;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use crate::cache_write::{write_kap_co_x_table_cache, write_kap_x_table_cache};
use crate::controls_io::{
    alloc_kap_handle_using_inlist, get_kap_controls, kap_def_init,
    kap_get_control_namelist, kap_init, kap_set_control_namelist,
    kap_setup_hooks, read_controls_file, read_namelist,
    set_controls_for_writing, set_kap_controls, write_namelist, KapDefState,
    KapNamelist,
};
use crate::loader::{KapCoSubTable, KapCoXTable, KapXTable, RawKapGrid};
use crate::op_mono::fortran_unformatted::SeqUnformatted;
use crate::op_mono::get_op_mono_params;
use crate::op_mono::master_grid::{read_master_grid, Dims, NEL, NP};
use crate::op_mono::mombarg::{select_stencil, StencilFailure, StencilRule};
use crate::op_mono::mombarg_grad::{
    clamp_gamma, compute_gamma_grid, compute_grad, compute_grad_fast,
    compute_grad_fast_raw, eval_lgrad_from_gamma, MombargGradState,
};
use crate::op_mono::op4stars::{op_dload, KZ};
use crate::op_mono::op_osc::{
    abund, deriv, deriv3, eval_alt_op, findne, findux, fint, fintp, get,
    interp, interp2, interp3, jrange, mix, op_mono_alt_get_kap, p1, p2, px1,
    px2, rd, ross, scatt, screen1, xindex, yindex,
};
use crate::op_mono::{OpMonoArgs, OpMonoError};
use crate::other_opacity::{
    null_other_compton_opacity, null_other_elect_cond_opacity,
    null_other_radiative_opacity,
};
use crate::types::KapError;
use crate::unit_tests::op_mono_helpers::{encode, words, Item};

fn unique_temp_dir(tag: &str) -> std::path::PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "spyres_kap_{tag}_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn test_null_other_opacity_stubs_return_ierr_minus_one() {
    let (k1, dr1, dt1, i1) =
        null_other_compton_opacity(1, 1e-6, 1e7, 0.0, 0.0, 0.0, -5.0, 0.0, 0.0);
    assert_eq!(i1, -1);
    assert!(k1.is_nan() && dr1.is_nan() && dt1.is_nan());

    let (k2, dr2, dt2, i2) = null_other_elect_cond_opacity(1, 1.0, -3.0, 5.0);
    assert_eq!(i2, -1);
    assert!(k2.is_nan() && dr2.is_nan() && dt2.is_nan());

    let (fl, fh, ft, k3, dr3, dt3, i3) = null_other_radiative_opacity(
        1, 0.7, 0.02, 0.0, 0.0, 0.0, 0.0, -4.0, 5.0,
    );
    assert_eq!(i3, -1);
    assert!(
        fl.is_nan()
            && fh.is_nan()
            && ft.is_nan()
            && k3.is_nan()
            && dr3.is_nan()
            && dt3.is_nan()
    );
}

#[test]
fn test_kap_def_init_and_controls_namelist_roundtrip() {
    let dir = unique_temp_dir("nml");
    let cache_dir = dir.join("cache");
    let mut state = KapDefState::default();
    kap_def_init(&mut state, cache_dir.to_str().unwrap());
    assert_eq!(state.op_mono_element_z[0], 1);
    assert_eq!(state.op_mono_element_z[16], 28);
    assert_eq!(state.kap_option_str[1], "gs98");
    assert_eq!(state.num_kap_xs[5], 30);
    assert_eq!(state.num_kap_zs[5], 41);
    assert_eq!(state.num_kap_low_t_zs[2], 7);
    assert!(cache_dir.is_dir());

    assert_eq!(kap_init(&mut state, true, cache_dir.to_str().unwrap()), 0);
    assert!(state.kap_is_initialized);

    let extra_path = dir.join("extra_kap.inlist");
    fs::write(
        &extra_path,
        "&kap\n  cubic_interpolation_in_x = .true.\n  kap_ctrl(2) = 2.5d0\n/\n",
    )
    .unwrap();
    let main_path = dir.join("inlist_kap");
    fs::write(
        &main_path,
        format!(
            "&kap\n  Zbase = 0.014d0\n  kap_file_prefix = 'a09'\n  \
             read_extra_kap_inlist(1) = .true.\n  extra_kap_inlist_name(1) = '{}'\n/\n",
            extra_path.display()
        ),
    )
    .unwrap();

    let h =
        alloc_kap_handle_using_inlist(&mut state, main_path.to_str().unwrap())
            .unwrap();
    assert_eq!(state.handles[h - 1].cfg.zbase, 0.014);
    assert!(state.handles[h - 1].cfg.cubic_interpolation_in_x);
    assert_eq!(state.handles[h - 1].cfg.kap_ctrl[1], 2.5);
    assert!(state.handles[h - 1].other_elect_cond_opacity.is_some());

    // Direct kap_setup_hooks / read_namelist / set & get roundtrip
    kap_setup_hooks(&mut state, h).unwrap();
    let val = kap_get_control_namelist(&state, h, "zbase").unwrap();
    assert!(val.contains("0.014"), "val={val}");
    kap_set_control_namelist(&mut state, h, "zbase", "0.02d0").unwrap();
    assert_eq!(state.handles[h - 1].cfg.zbase, 0.02);

    let out_nml = dir.join("written_kap.nml");
    write_namelist(&state, h, out_nml.to_str().unwrap()).unwrap();
    let written = fs::read_to_string(&out_nml).unwrap();
    assert!(written.contains("ZBASE=0.02"));

    let h2 = alloc_kap_handle_using_inlist(&mut state, "").unwrap();
    read_namelist(&mut state, h2, out_nml.to_str().unwrap()).unwrap();
    assert_eq!(state.handles[h2 - 1].cfg.zbase, 0.02);
    set_kap_controls(&mut state, h2, "show_info", ".true.").unwrap();
    assert_eq!(
        get_kap_controls(&state.handles[h2 - 1], "show_info").unwrap(),
        "T"
    );
    let snap = set_controls_for_writing(&state.handles[h2 - 1]);
    assert!(snap.show_info);

    // Recursion depth limit >= 10
    let mut nml = KapNamelist::default();
    let err = read_controls_file(&mut state, h2, &mut nml, "", 10).unwrap_err();
    assert!(matches!(err, KapError::InvalidOption(_)));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_write_kap_cache_records_match_fortran_sequential_layout() {
    let log_rs = vec![-8.0, -7.0, -6.0, -5.0];
    let log_ts = vec![3.5, 4.0, 4.5, 5.0];
    let raw_grid = RawKapGrid::ScaledI16(vec![100_i16; 16]);
    let xt = KapXTable {
        x: 0.7,
        z: 0.02,
        log_r_min: -8.0,
        log_r_max: -5.0,
        log_t_min: 3.5,
        log_t_max: 5.0,
        log_rs: log_rs.clone(),
        log_ts: log_ts.clone(),
        raw_grid: Some(raw_grid.clone()),
        spline: OnceLock::new(),
    };
    let mut buf = Vec::new();
    write_kap_x_table_cache(&[xt], 0, &mut buf, 7, false).unwrap();
    let mut seq = SeqUnformatted::new(buf);
    let mut r1 = seq.next_record().unwrap();
    assert_eq!(r1.i32().unwrap(), 7);
    assert_eq!(r1.i32().unwrap(), 4);
    assert_eq!(r1.i32().unwrap(), 4);
    let _r2 = seq.next_record().unwrap();
    let mut r3 = seq.next_record().unwrap();
    assert_eq!(r3.i32().unwrap(), 1);
    assert_eq!(r3.i32().unwrap(), 1);
    let _r4 = seq.next_record().unwrap();
    let _r5 = seq.next_record().unwrap();
    assert!(seq.next_record().is_err());

    let mut co_table_numbers = [[-1_i32; 8]; 8];
    co_table_numbers[0][0] = 1;
    let co_xt = KapCoXTable {
        x: 0.0,
        z: 0.02,
        present: true,
        num_co_tables: 1,
        num_dxc_gt_dxo: 0,
        log_r_min: -8.0,
        log_r_max: -5.0,
        log_t_min: 3.5,
        log_t_max: 5.0,
        log_rs,
        log_ts,
        co_table_numbers,
        next_dxo_table: vec![-1],
        next_dxc_table: vec![-1],
        co_tables: vec![KapCoSubTable {
            dxc: 0.0,
            dxo: 0.0,
            dxc_lookup: -1.677,
            dxo_lookup: -1.677,
            raw_grid: Some(raw_grid),
            spline: OnceLock::new(),
        }],
    };
    let mut co_buf = Vec::new();
    write_kap_co_x_table_cache(&[co_xt], 0, &mut co_buf, 4, 4, 3).unwrap();
    let mut co_seq = SeqUnformatted::new(co_buf);
    assert_eq!(co_seq.next_record().unwrap().i32().unwrap(), 3);
    assert!(co_seq.next_record().is_ok()); // scalar header
    assert!(co_seq.next_record().is_ok()); // CO tables metadata
    assert!(co_seq.next_record().is_ok()); // logRs, logTs
    assert!(co_seq.next_record().is_ok()); // subtable 1 scalars
    assert!(co_seq.next_record().is_ok()); // subtable 1 kap_table
    assert!(co_seq.next_record().is_err());
}

#[test]
fn test_get_op_mono_params_and_mombarg_grad_smoke() {
    assert_eq!(get_op_mono_params(), (10000, 17, 17));

    // Tiny wrong-shape grid validates dimension error guards cleanly
    let tiny_rec = format!(
        "{:02} {:03} {:03} {:>14} {:>14} {:>12} {:>13}",
        1,
        140,
        14,
        "001.0000000000",
        "001.0000000000",
        "1.000000e+00",
        "0.000000e+00"
    );
    let tiny_grid = read_master_grid(
        BufReader::new(tiny_rec.as_bytes()),
        Dims {
            nel: 1,
            np: 1,
            nptot: 1,
        },
    )
    .unwrap();
    let fk = [1.0 / 17.0; NEL];
    assert!(matches!(
        compute_grad(&tiny_grid, 1, &fk, 5.0, -5.0, 1.0, 1.0).unwrap_err(),
        OpMonoError::Stop(_)
    ));
    assert!(matches!(
        compute_gamma_grid(&tiny_grid, &fk).unwrap_err(),
        OpMonoError::Stop(_)
    ));
    assert!(matches!(
        compute_grad_fast(
            &tiny_grid,
            1,
            &fk,
            5.0,
            -5.0,
            1.0,
            1.0,
            &[],
            &[],
            &[],
            &[],
        )
        .unwrap_err(),
        OpMonoError::Stop(_)
    ));

    // Constant-grid end-to-end validation of compute_grad_fast_raw
    let mut ite = Vec::with_capacity(NP);
    let mut jne = Vec::with_capacity(NP);
    for t in (140..=214).step_by(2) {
        for j in (14..=100).step_by(2) {
            if ite.len() < NP {
                ite.push(t);
                jne.push(j);
            }
        }
    }
    while ite.len() < NP {
        ite.push(216);
        jne.push(14);
    }
    let log_t_pcg: Vec<f64> =
        ite.iter().map(|&t| 0.025 * f64::from(t)).collect();
    let log_rho_pcg: Vec<f64> =
        jne.iter().map(|&j| 0.25 * f64::from(j) - 10.0).collect();
    let lgamm_pcg = vec![[-2.0_f64; NP]; NEL];
    let lkap_face_pcg = vec![0.5_f64; NP];
    let amamu = [1.0_f64; NEL];
    let lgrad = compute_grad_fast_raw(
        1,
        1.0,
        &ite,
        &jne,
        &amamu,
        0.025 * 160.0 + 0.01,
        0.25 * 40.0 - 10.0 + 0.05,
        4.0 * spyres_const::PI,
        1.0,
        &log_t_pcg,
        &log_rho_pcg,
        &lgamm_pcg,
        &lkap_face_pcg,
    )
    .unwrap();
    assert_eq!(lgrad[0], -30.0);
    assert_eq!(lgrad[1], -30.0);
    assert!((lgrad[5] - (0.5 - 10.476_820_702_927_927 - 2.0)).abs() < 1e-10);

    // MombargGradState slot checks (#1312) + ComputeGrad gives up after tries > 2
    let gstate = MombargGradState::default();
    assert!(matches!(
        gstate.call_compute_gamma_grid_mombarg(&tiny_grid, 3, &fk),
        Err(OpMonoError::Unset(_))
    ));
    assert!(matches!(
        gstate.call_compute_grad_mombarg(
            &tiny_grid, 1, 1, 0.5, &fk, 1e5, 1e-5, 1.0, 1.0
        ),
        Err(OpMonoError::Unset(_))
    ));
    assert_eq!(clamp_gamma(-1.0), 10.0e-30);
    let lg_direct = eval_lgrad_from_gamma(
        &amamu,
        1.0,
        0.5,
        &[-2.0; NEL - 2],
        4.0 * spyres_const::PI,
        1.0,
    );
    assert!((lg_direct[5] - lgrad[5]).abs() < 1e-12);
    let err_grad = select_stencil(
        StencilRule::ComputeGrad,
        1,
        &ite[..9],
        &jne[..9],
        &log_t_pcg[..9],
        &log_rho_pcg[..9],
        4.0,
        -5.0,
    )
    .unwrap_err();
    assert!(matches!(err_grad, StencilFailure::CannotFindPoints(_)));
}

#[test]
fn test_op_osc_helpers_and_eval_alt_op_smoke() {
    assert_eq!(fint(&[-3.0, -1.0, 1.0, 3.0], 0.5), 0.5);
    assert!((fintp(&[-3.0, -1.0, 1.0, 3.0], 0.5) - 1.0).abs() < 1e-6);
    assert!(xindex(3.4, 2).is_none());
    let (ilab, xi, ih) = xindex(5.0, 2).unwrap();
    assert_eq!(ih, [98, 99, 100, 101, 102, 103]);
    assert_eq!(ilab, [196, 198, 200, 202, 204, 206]);
    assert_eq!(xi, -1.0);
    let (jhmin, jhmax) = jrange(&ih, 2).unwrap();
    assert!(jhmin < jhmax);
    let (jh, _) = yindex(jhmin, jhmax, 12.0, 2);
    assert_eq!(jh.len(), 6);
    let flr = [[0.0_f32; 4]; 4];
    assert_eq!(findux(&flr, 0.0, 0.0), 0.0);

    // deriv3 & interp3 & interp
    assert!(
        (deriv3([1.0, 2.0, 4.0], [0.0, 1.0, 2.0]).unwrap() - 1.5).abs() < 1e-5
    );
    assert!(matches!(
        deriv3([1.0, 1.0, 1.0], [0.0, 1.0, 2.0]),
        Err(OpMonoError::Unset(_))
    ));
    let mut rossl = [[0.0_f32; 6]; 6];
    for (i, row) in rossl.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let fi = i as f32;
            let fj = j as f32;
            *cell = 1.0
                + 0.1 * fi
                + 0.05 * fi * fi
                + 0.2 * fj
                + 0.03 * fj * fj
                + 0.02 * fi * fj;
        }
    }
    let (g, gx, gy) = interp(&rossl, 0.0, 0.0, 2, 0.0, 0.5).unwrap();
    assert!((g - 2.375).abs() < 1e-4, "g={g}");
    assert!((gy - 0.4).abs() < 1e-4, "gy={gy}");
    assert!((gx - 8.0).abs() < 1e-4, "gx={gx}");

    let (fx, fy, fxy) = deriv(&rossl);
    let (g2, _, _) = interp2(&rossl, &fx, &fy, &fxy, 0.0, 0.0).unwrap();
    assert!((g2 - g).abs() < 1e-4);
    assert!(matches!(get(&mut [0.0; 6], 7), Err(OpMonoError::Unset(_))));
    assert!(matches!(
        interp2(&rossl, &fx, &fy, &fxy, 6.0, 0.0),
        Err(OpMonoError::Unset(_))
    ));
    assert!((p1(2.0, 2.0, 3.0) - 1.0).abs() < 1e-6);
    assert!(p2(2.0, 2.0, 3.0).abs() < 1e-6);
    assert!(px1(2.0, 2.0, 3.0).abs() < 1e-6);
    assert!(px2(3.0, 2.0, 3.0).abs() < 1e-6);
    assert!(
        (interp3([[1.0; 2]; 2], [[0.0; 2]; 2], [[0.0; 2]; 2], 0.2, -0.3) - 1.0)
            .abs()
            < 1e-6
    );
    let rs_flat = vec![2.0_f32; 10 * 36];
    let r_out = ross(0.0, 0.1, 10, &rs_flat);
    assert!(
        (r_out[0][0] - (spyres_math::log10(2.0) - 16.552_80) as f32).abs()
            < 1e-5
    );

    // End-to-end eval_alt_op + op_mono_alt_get_kap on synthetic Op4Stars
    let dir = unique_temp_dir("alt_op");
    let ntot = 300_usize;
    let um: Vec<f32> = (0..ntot)
        .map(|i| {
            let t = i as f64 / (ntot - 1) as f64;
            (0.0732_f64 * spyres_math::pow(20.0_f64 / 0.0732, t)) as f32
        })
        .collect();
    for (i, &z) in KZ.iter().enumerate() {
        let n = i + 1;
        fs::write(
            dir.join(format!("m{z:02}.index")),
            format!(
                "{z:10} 1.0080  : IZ, AMAMU\n       140  320    2  : ITE1, ITE2, ITE3\n  \
                 7.32E-02  2.00E+01  : UMIN, UMAX\n {z:9} {ntot:9}  : NCRSE,NTOT\n    1.00E-03  : DPACK\n"
            ),
        )
        .unwrap();
        let mut items = vec![Item::R(0.001), Item::I(ntot as i32)];
        items.extend(um.iter().map(|&u| Item::R(u)));
        fs::write(
            dir.join(format!("m{z:02}.mesh")),
            encode(&[words(&items)], 1 << 20),
        )
        .unwrap();
        for it in (140..=320).step_by(2) {
            let mut recs = vec![words(&[
                Item::I(z),
                Item::I(it),
                Item::R(1.0),
                Item::R(0.0732),
                Item::R(20.0),
                Item::I(100),
                Item::I(ntot as i32),
                Item::R(0.001),
                Item::I(48),
                Item::I(92),
                Item::I(2),
            ])];
            let it_idx = f64::from((it - 140) / 2);
            for (j_idx_u, jne) in (48..=92).step_by(2).enumerate() {
                let j_idx = j_idx_u as f64;
                let cs_scale = 2.0_f64
                    * spyres_math::exp(
                        0.01 * it_idx
                            + 0.002 * it_idx * it_idx
                            + 0.03 * j_idx
                            + 0.003 * j_idx * j_idx
                            + 0.001 * it_idx * j_idx,
                    );
                let cs_vec: Vec<Item> = um
                    .iter()
                    .map(|&u| {
                        Item::R(
                            (cs_scale
                                * spyres_math::pow4(0.0732_f64 / f64::from(u)))
                                as f32,
                        )
                    })
                    .collect();
                recs.push(words(&[
                    Item::I(jne),
                    Item::R(1.0),
                    Item::R(1.0),
                    Item::R(1.0),
                    Item::I(-1),
                    Item::I(0),
                    Item::R(1.0),
                    Item::R(0.5),
                ]));
                recs.push(words(&[Item::I(0)]));
                recs.push(words(&cs_vec));
            }
            fs::write(
                dir.join(format!("m{z:02}.{it}")),
                encode(&recs, 1 << 20),
            )
            .unwrap();
            if n > 2 {
                let mut arecs =
                    vec![words(&[Item::I(0), Item::I(0), Item::I(0)])];
                for jne in (48..=92).step_by(2) {
                    arecs.push(words(&[Item::I(jne), Item::I(0)]));
                }
                fs::write(
                    dir.join(format!("a{z:02}.{it}")),
                    encode(&arecs, 1 << 20),
                )
                .unwrap();
            }
        }
    }
    let data = op_dload(&dir).unwrap();
    let args = OpMonoArgs {
        nel: 1,
        izzp: vec![1],
        fap: vec![1.0],
        fac: vec![1.0],
    };
    assert!(matches!(
        op_mono_alt_get_kap(&data, false, &args, 5.0, -4.2, false),
        Err(OpMonoError::Ierr(-1, _))
    ));
    let out =
        op_mono_alt_get_kap(&data, true, &args, 5.0, -4.2, false).unwrap();
    assert!(out.g1.is_finite() && out.gx1.is_finite() && out.gy1.is_finite());

    let res_screen = eval_alt_op(&data, &args, 5.0, -4.2, true).unwrap();
    assert!(
        res_screen.g1.is_finite()
            && res_screen.gx1.is_finite()
            && res_screen.gy1.is_finite()
    );

    let mut izz = [0_i32; 17];
    izz[0] = 1;
    let mut fa = [0.0_f32; 17];
    fa[0] = 1.0;
    let (flmu, nkz) = abund(1, &izz, &fa).unwrap();
    let fne =
        findne(&data, &ilab, &fa, 1, &nkz, 24, 45, -4.2, 0.0, flmu, 2).unwrap();
    let (ff_b, rr_b) =
        rd(&data, 1, &nkz, &izz, &ilab, &jh, ntot, &[1.0]).unwrap();
    let (mut rs_b, rion_b) = mix(ntot, 1, &fa, &ff_b, &rr_b);
    let msh = data.msh().unwrap();
    scatt(
        &ih,
        &jh,
        &rion_b,
        &msh.uf,
        &mut rs_b,
        &msh.umesh,
        &msh.semesh,
        msh.dscat,
        ntot,
        fne.epa,
    )
    .unwrap();
    screen1(
        &data, &ih, &jh, &rion_b, &msh.umesh, ntot, fne.epa, &mut rs_b,
    )
    .unwrap();

    let kap_std = crate::op_mono::kap_get_op_mono_with_alt(
        &data,
        &crate::KapConfig::default(),
        1.0,
        -4.2,
        5.0,
        false,
        &args,
        false,
    )
    .unwrap();
    let kap_alt = crate::op_mono::kap_get_op_mono_with_alt(
        &data,
        &crate::KapConfig::default(),
        1.0,
        -4.2,
        5.0,
        true,
        &args,
        false,
    )
    .unwrap();
    assert!(
        kap_std.kap.is_finite()
            && kap_alt.kap.is_finite()
            && kap_std.ierr == 0
            && kap_alt.ierr == 0
    );

    let _ = fs::remove_dir_all(&dir);
}
