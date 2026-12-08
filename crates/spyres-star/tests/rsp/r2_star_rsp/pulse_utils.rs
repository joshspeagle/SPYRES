// SPDX-License-Identifier: GPL-3.0-or-later
//! `star/private/pulse_utils.f90` oracle sections (case ids `pu_*`).

use spyres_star::pulse::gyre_data::GyreDataInput;
use spyres_star::pulse::utils::{
    eval_center_d2_strict, eval_center_opt, eval_center_rho_strict,
    eval_center_strict, eval_center_x, eval_face_a_ast_strict, eval_face_opt,
    eval_face_rho_strict, eval_face_strict, eval_face_x,
    set_segment_indices_strict,
};

use super::{fi, fk, Oracle};

const ORACLE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/star_rsp_r2_oracles/",
    "mesa_26_4_1_star_rsp_r2_oracles.tsv"
));

fn check_0ulp(o: &mut Oracle, case: &str, field: &str, got: f64) {
    o.check_bits(case, field, got.to_bits());
}

fn base_gyre_input<'a>() -> GyreDataInput<'a> {
    GyreDataInput {
        r: &[],
        m: &[],
        m_grav: &[],
        dm: &[],
        dq: &[],
        rmid: &[],
        l: &[],
        peos: &[],
        rho: &[],
        t: &[],
        mu: &[],
        brunt_n2: &[],
        grav: &[],
        cgrav: &[],
        gamma1: &[],
        grada: &[],
        chi_t: &[],
        chi_rho: &[],
        grad_t: &[],
        opacity: &[],
        d_opacity_dlnt: &[],
        d_opacity_dlnd: &[],
        eps_nuc: &[],
        d_epsnuc_dlnt: &[],
        d_epsnuc_dlnd: &[],
        omega: &[],
        photosphere_r: 0.0,
        gyre_data_schema: 100,
        rotation_flag: false,
        interpolate_rho_for_pulse_data: false,
        add_double_points_to_pulse_data: false,
        threshold_grad_mu_for_double_point: 0.0,
        max_number_of_double_points: 0,
        calculate_brunt_n2: false,
        eps_grav: None,
        atm: None,
    }
}

fn in_usize(o: &mut Oracle, cid: &str, fld: &str) -> usize {
    usize::try_from(o.input_int(cid, fld)).unwrap()
}

fn in_i32(o: &mut Oracle, cid: &str, fld: &str) -> i32 {
    i32::try_from(o.input_int(cid, fld)).unwrap()
}

fn read_vec(o: &mut Oracle, cid: &str, name: &str, nz: usize) -> Vec<f64> {
    (1..=nz).map(|k| o.input(cid, &fk(name, k))).collect()
}

fn read_xa(o: &mut Oracle, cid: &str, species: usize, nz: usize) -> Vec<f64> {
    let mut xa = vec![0.0_f64; nz * species];
    for k in 1..=nz {
        for i in 1..=species {
            let fld = format!("xa_{i}({k})");
            xa[(k - 1) * species + (i - 1)] = o.input(cid, &fld);
        }
    }
    xa
}

fn run_seg_case(o: &mut Oracle, cid: &str) {
    let nz = in_usize(o, cid, "nz");
    let add_dp = o.input_int(cid, "add_double_points_to_pulse_data") != 0;
    let incl_last = o.input_int(cid, "include_last_face") != 0;
    let thresh = o.input(cid, "threshold_grad_mu_for_double_point");
    let max_dp = in_i32(o, cid, "max_number_of_double_points");
    let mu = read_vec(o, cid, "mu", nz);
    let peos = read_vec(o, cid, "Peos", nz);
    let r = vec![1.0e11; nz];

    let mut inp = base_gyre_input();
    inp.r = &r;
    inp.mu = &mu;
    inp.peos = &peos;
    inp.add_double_points_to_pulse_data = add_dp;
    inp.threshold_grad_mu_for_double_point = thresh;
    inp.max_number_of_double_points = max_dp;

    let (k_a, k_b) = set_segment_indices_strict(&inp, incl_last)
        .expect("set_segment_indices_strict");
    o.check_int(cid, "n_sg", i64::try_from(k_a.len()).unwrap());
    for (idx, (&ka, &kb)) in k_a.iter().zip(&k_b).enumerate() {
        let sg = idx + 1;
        o.check_int(cid, &fi("k_a", sg), i64::try_from(ka).unwrap());
        o.check_int(cid, &fi("k_b", sg), i64::try_from(kb).unwrap());
    }
}

fn run_eval_face_case(o: &mut Oracle, cid: &str) {
    let nz = in_usize(o, cid, "nz");
    let k_a = in_usize(o, cid, "k_a");
    let k_b = in_usize(o, cid, "k_b");
    let has_limits = o.has(cid, "in", "v_lo");
    let (v_lo, v_hi) = if has_limits {
        (Some(o.input(cid, "v_lo")), Some(o.input(cid, "v_hi")))
    } else {
        (None, None)
    };
    let dq = read_vec(o, cid, "dq", nz);
    let v = read_vec(o, cid, "v", nz);

    for k in k_a..=k_b + 1 {
        if has_limits {
            let got_lo =
                eval_face_opt(&dq, &v, k, k_a, k_b, v_lo, None).unwrap();
            o.check(cid, &fk("v_lo_only", k), got_lo);
            let got_hi =
                eval_face_opt(&dq, &v, k, k_a, k_b, None, v_hi).unwrap();
            o.check(cid, &fk("v_hi_only", k), got_hi);
            let got_both =
                eval_face_opt(&dq, &v, k, k_a, k_b, v_lo, v_hi).unwrap();
            o.check(cid, &fk("v_both", k), got_both);
        } else {
            let got = eval_face_strict(&dq, &v, k, k_a, k_b).unwrap();
            check_0ulp(o, cid, &fk("v_face", k), got);
        }
    }
}

fn run_eval_face_x_case(o: &mut Oracle, cid: &str) {
    let nz = in_usize(o, cid, "nz");
    let species = in_usize(o, cid, "species");
    let k_a = in_usize(o, cid, "k_a");
    let k_b = in_usize(o, cid, "k_b");
    let dq = read_vec(o, cid, "dq", nz);
    let xa = read_xa(o, cid, species, nz);

    for k in k_a..=k_b + 1 {
        for (i_1b, name) in
            [(0usize, "x_i0"), (1, "x_i1"), (2, "x_i2"), (3, "x_i3")]
        {
            let fld = fk(name, k);
            if o.has(cid, "out", &fld) {
                let got =
                    eval_face_x(&xa, species, i_1b, &dq, k, k_a, k_b).unwrap();
                o.check(cid, &fld, got);
            }
        }
    }
}

fn run_eval_face_a_ast_case(o: &mut Oracle, cid: &str) {
    let nz = in_usize(o, cid, "nz");
    let k_a = in_usize(o, cid, "k_a");
    let k_b = in_usize(o, cid, "k_b");
    let dq = read_vec(o, cid, "dq", nz);
    let brunt_n2 = read_vec(o, cid, "brunt_N2", nz);
    let r = read_vec(o, cid, "r", nz);
    let grav = read_vec(o, cid, "grav", nz);

    let mut inp = base_gyre_input();
    inp.dq = &dq;
    inp.brunt_n2 = &brunt_n2;
    inp.r = &r;
    inp.grav = &grav;
    inp.calculate_brunt_n2 = true;

    for k in k_a..=k_b + 1 {
        let got = eval_face_a_ast_strict(&inp, k, k_a, k_b).unwrap();
        o.check(cid, &fk("A_ast", k), got);
    }
}

fn run_eval_face_rho_case(o: &mut Oracle, cid: &str) {
    let nz = in_usize(o, cid, "nz");
    let k_a = in_usize(o, cid, "k_a");
    let k_b = in_usize(o, cid, "k_b");
    let rho = read_vec(o, cid, "rho", nz);
    let r = read_vec(o, cid, "r", nz);
    let rmid = read_vec(o, cid, "rmid", nz);
    let dm = read_vec(o, cid, "dm", nz);

    let mut inp = base_gyre_input();
    inp.rho = &rho;
    inp.r = &r;
    inp.rmid = &rmid;
    inp.dm = &dm;

    for k in k_a..=k_b + 1 {
        let got = eval_face_rho_strict(&inp, k, k_a, k_b).unwrap();
        o.check(cid, &fk("rho_face", k), got);
    }
}

fn run_eval_center_case(o: &mut Oracle, cid: &str) {
    let nz = in_usize(o, cid, "nz");
    let k_a = in_usize(o, cid, "k_a");
    let k_b = in_usize(o, cid, "k_b");
    let v_lo = o.input(cid, "v_lo");
    let v_hi = o.input(cid, "v_hi");
    let r = read_vec(o, cid, "r", nz);
    let v = read_vec(o, cid, "v", nz);

    o.check(
        cid,
        "v_center",
        eval_center_strict(&r, &v, k_a, k_b).unwrap(),
    );
    o.check(
        cid,
        "v_center_lo",
        eval_center_opt(&r, &v, k_a, k_b, Some(v_lo), None).unwrap(),
    );
    o.check(
        cid,
        "v_center_hi",
        eval_center_opt(&r, &v, k_a, k_b, None, Some(v_hi)).unwrap(),
    );
    o.check_opt(
        cid,
        "v_center_both",
        eval_center_opt(&r, &v, k_a, k_b, Some(v_lo), Some(v_hi)).unwrap(),
    );
}

fn run_eval_center_x_case(o: &mut Oracle, cid: &str) {
    let nz = in_usize(o, cid, "nz");
    let species = in_usize(o, cid, "species");
    let k_a = in_usize(o, cid, "k_a");
    let k_b = in_usize(o, cid, "k_b");
    let rmid = read_vec(o, cid, "rmid", nz);
    let xa = read_xa(o, cid, species, nz);

    for (i_1b, name) in
        [(0usize, "x_i0"), (1, "x_i1"), (2, "x_i2"), (3, "x_i3")]
    {
        let got = eval_center_x(&xa, species, i_1b, &rmid, k_a, k_b).unwrap();
        o.check(cid, name, got);
    }
}

fn run_eval_center_rho_case(o: &mut Oracle, cid: &str) {
    let nz = in_usize(o, cid, "nz");
    let rmid = read_vec(o, cid, "rmid", nz);
    let rho = read_vec(o, cid, "rho", nz);
    let m = read_vec(o, cid, "m", nz);
    let dm = read_vec(o, cid, "dm", nz);
    let k_b_8 = in_usize(o, cid, "k_b_8");
    let k_b_5 = in_usize(o, cid, "k_b_5");

    let mut inp = base_gyre_input();
    inp.rmid = &rmid;
    inp.rho = &rho;
    inp.m = &m;
    inp.dm = &dm;

    o.check(cid, "rho_c_8", eval_center_rho_strict(&inp, k_b_8));
    o.check(cid, "rho_c_5", eval_center_rho_strict(&inp, k_b_5));
}

fn run_eval_center_d2_case(o: &mut Oracle, cid: &str) {
    let nz = in_usize(o, cid, "nz");
    let r = read_vec(o, cid, "r", nz);
    let v = read_vec(o, cid, "v", nz);

    o.check(
        cid,
        "d2_single",
        eval_center_d2_strict(&r, &v, 6, 6).unwrap(),
    );
    o.check(
        cid,
        "d2_seg3_8",
        eval_center_d2_strict(&r, &v, 3, 8).unwrap(),
    );
    o.check(
        cid,
        "d2_seg1_4",
        eval_center_d2_strict(&r, &v, 1, 4).unwrap(),
    );
}

/// Replays every `pu_*` case.
pub(crate) fn run(o: &mut Oracle) {
    for cid in o.case_ids("pu_") {
        if cid.starts_with("pu_seg_") {
            run_seg_case(o, &cid);
        } else if cid.starts_with("pu_ef_") {
            run_eval_face_case(o, &cid);
        } else if cid.starts_with("pu_efx_") {
            run_eval_face_x_case(o, &cid);
        } else if cid.starts_with("pu_efa_") {
            run_eval_face_a_ast_case(o, &cid);
        } else if cid.starts_with("pu_efr_") {
            run_eval_face_rho_case(o, &cid);
        } else if cid.starts_with("pu_ec_") {
            run_eval_center_case(o, &cid);
        } else if cid.starts_with("pu_ecx_") {
            run_eval_center_x_case(o, &cid);
        } else if cid.starts_with("pu_ecr_") {
            run_eval_center_rho_case(o, &cid);
        } else if cid.starts_with("pu_ecd2_") {
            run_eval_center_d2_case(o, &cid);
        } else {
            panic!("unhandled pu_ case id: {cid}");
        }
    }
}

#[test]
fn pulse_utils_r2_rows_match_mesa_26_4_1_at_zero_ulp() {
    let mut o = Oracle::load_from(ORACLE_TSV);
    run(&mut o);
    o.finish_slice();
}
