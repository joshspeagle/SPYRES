// SPDX-License-Identifier: GPL-3.0-or-later
//! Batch 1: `mass_utils` (`real(qp)`), `adjust_mass`, and `eps_mdot` 0-ULP oracles (#1590).

use spyres_const::{M_SUN, SECYER};
use spyres_math::Quad;
use spyres_star::mesh::adjust_mass::{compute_delta_m, do_adjust_mass_step};
use spyres_star::mesh::eps_mdot::{
    eval_total_energy_profile, find_mass_flux,
    total_energy_profile_before_adjust_mass,
};
use spyres_star::mesh::mass_utils::{
    accurate_mass_difference, compute_pass_fraction, find_j_ranges,
    integrate_conserved, make_compressed_intersect, prepare_pass_fraction,
    reconstruct_m, reconstruct_xm, zero_slot,
};
use spyres_star::{
    apply_uniform_rotation, load_zams_model, set_hydro_vars, StarControls,
    StarJobControls,
};

const ORACLE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/star_init_r2_oracles/mesa_26_4_1_star_init_r2_oracles.tsv"
));

use super::{from_hex_f64, from_hex_qp};

fn rows_with_prefix(prefix: &str) -> Vec<Vec<&'static str>> {
    super::rows_with_prefix_in(ORACLE_TSV, prefix)
}

fn q_e27() -> Quad {
    let e9 = Quad::from_i64(1_000_000_000);
    e9 * e9 * e9
}

fn q_dm_1based(mults: &[i64]) -> Vec<Quad> {
    let scale = q_e27();
    let mut out = zero_slot(mults.len());
    for (idx, &m) in mults.iter().enumerate() {
        out[idx + 1] = Quad::from_i64(m) * scale;
    }
    out
}

#[test]
fn mass_utils_quad_and_conserved_0ulp() {
    let dm1 = q_dm_1based(&[10, 25, 50, 120, 300, 400]);
    let dm2 = q_dm_1based(&[15, 20, 45, 150, 250, 400]);
    let dm3 = q_dm_1based(&[8, 22, 40, 100, 310, 420]);
    let dm_rezone = q_dm_1based(&[12, 23, 50, 120, 300, 400]);
    let nz = 6_usize;

    let recon_rows = rows_with_prefix("MU_RECON");
    assert_eq!(recon_rows.len(), nz);
    for row in recon_rows {
        let j: usize = row[1].parse().unwrap();
        let exp_m = from_hex_qp(row[2]);
        let exp_xm = from_hex_qp(row[3]);
        assert_eq!(
            reconstruct_m(&dm1, nz, j).to_bits(),
            exp_m.to_bits(),
            "MU_RECON reconstruct_m j={j}"
        );
        assert_eq!(
            reconstruct_xm(&dm1, j).to_bits(),
            exp_xm.to_bits(),
            "MU_RECON reconstruct_xm j={j}"
        );
    }

    let amd_rows = rows_with_prefix("MU_AMD");
    assert_eq!(amd_rows.len(), (nz + 1) * (nz + 1));
    for row in amd_rows {
        let j: usize = row[1].parse().unwrap();
        let k: usize = row[2].parse().unwrap();
        let exp = from_hex_qp(row[3]);
        assert_eq!(
            accurate_mass_difference(&dm1, &dm2, j, k, nz).to_bits(),
            exp.to_bits(),
            "MU_AMD j={j} k={k}"
        );
    }

    let mut vals_old = vec![vec![0.0_f64; 2]; nz + 1];
    for (i, slot) in vals_old.iter_mut().enumerate().skip(1) {
        slot[0] = 0.70 - 0.05 * ((i - 1) as f64);
        slot[1] = 1.0e15 + 2.0e14 * (i as f64);
    }
    let vals_outside = [0.74_f64, 3.0e15_f64];

    let ci_rows = rows_with_prefix("MU_CI");
    let iminmax_rows = rows_with_prefix("MU_IMINMAX");
    let pf_rows = rows_with_prefix("MU_PF");
    let jrng_rows = rows_with_prefix("MU_JRNG");
    let int_rows = rows_with_prefix("MU_INT");

    for (cid, dm_new) in
        [("accrete", &dm2), ("loss", &dm3), ("rezone", &dm_rezone)]
    {
        let ci = make_compressed_intersect(dm_new, &dm1, nz);
        let case_ci: Vec<_> = ci_rows.iter().filter(|r| r[1] == cid).collect();
        assert_eq!(case_ci.len(), 2 * nz);
        for row in case_ci {
            let i: usize = row[2].parse().unwrap();
            let r1: i32 = row[3].parse().unwrap();
            let r2: i32 = row[4].parse().unwrap();
            let ov = from_hex_qp(row[5]);
            assert_eq!(ci.ranges[i], [r1, r2], "MU_CI ranges {cid} i={i}");
            assert_eq!(
                ci.mesh_intersects[i].to_bits(),
                ov.to_bits(),
                "MU_CI overlap {cid} i={i}"
            );
        }

        let mut mass_flux = zero_slot(nz + 1);
        for i in (1..=nz).rev() {
            mass_flux[i] = mass_flux[i + 1] + (dm_new[i] - dm1[i]);
        }
        let delta_m = mass_flux[1];
        if delta_m != Quad::ZERO {
            let pf = prepare_pass_fraction(
                nz,
                delta_m,
                dm_new,
                &ci.mesh_intersects,
                &ci.ranges,
            );
            for row in iminmax_rows.iter().filter(|r| r[1] == cid) {
                let j: usize = row[2].parse().unwrap();
                let imin: i32 = row[3].parse().unwrap();
                let imax: i32 = row[4].parse().unwrap();
                assert_eq!(
                    (pf.i_min[j], pf.i_max[j]),
                    (imin, imax),
                    "MU_IMINMAX {cid} j={j}"
                );
            }
            for row in pf_rows.iter().filter(|r| r[1] == cid) {
                let j: usize = row[2].parse().unwrap();
                let i: i32 = row[3].parse().unwrap();
                let exp = from_hex_qp(row[4]);
                assert_eq!(
                    compute_pass_fraction(i, j, &pf).to_bits(),
                    exp.to_bits(),
                    "MU_PF {cid} j={j} i={i}"
                );
            }
        }

        let (jmin, jmax) = find_j_ranges(nz, &ci.ranges, &mass_flux);
        for row in jrng_rows.iter().filter(|r| r[1] == cid) {
            let i: usize = row[2].parse().unwrap();
            let exp_min: i32 = row[3].parse().unwrap();
            let exp_max: i32 = row[4].parse().unwrap();
            assert_eq!(
                (jmin[i], jmax[i]),
                (exp_min, exp_max),
                "MU_JRNG {cid} i={i}"
            );
        }

        let vals_new =
            integrate_conserved(&vals_old, &vals_outside, dm_new, &dm1, nz, 2);
        for row in int_rows.iter().filter(|r| r[1] == cid) {
            let i: usize = row[2].parse().unwrap();
            let v0 = from_hex_f64(row[3]);
            let v1 = from_hex_f64(row[4]);
            assert_eq!(
                vals_new[i][0].to_bits(),
                v0.to_bits(),
                "MU_INT[0] {cid} i={i}"
            );
            assert_eq!(
                vals_new[i][1].to_bits(),
                v1.to_bits(),
                "MU_INT[1] {cid} i={i}"
            );
        }
    }
}

#[test]
fn adjust_mass_and_eps_mdot_0ulp() {
    let pre_rows = rows_with_prefix("AM_PRE");
    let post_rows = rows_with_prefix("AM_POST");
    let zone_rows = rows_with_prefix("AM_ZONE");
    assert_eq!(pre_rows.len(), 3);
    assert_eq!(post_rows.len(), 3);

    for icase in 1..=3_usize {
        let pre = pre_rows
            .iter()
            .find(|r| r[1].parse::<usize>().unwrap() == icase)
            .unwrap();
        let post = post_rows
            .iter()
            .find(|r| r[1].parse::<usize>().unwrap() == icase)
            .unwrap();
        let nz_exp: usize = pre[2].parse().unwrap();
        let mstar_pre = from_hex_f64(pre[4]);
        let mstar_dot = from_hex_f64(pre[5]);
        let dt = from_hex_f64(pre[6]);

        let mut controls = StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        };
        controls.mix_wind.eps_mdot_leak_frac_factor =
            if icase == 3 { 0.05 } else { 1.0 };
        let mut model = load_zams_model(controls, StarJobControls::default())
            .expect("load 1 Msun ZAMS");
        assert_eq!(model.nz, nz_exp);
        assert_eq!(model.mstar.to_bits(), mstar_pre.to_bits());
        model.dt = dt;
        model.mstar_dot = mstar_dot;
        set_hydro_vars(&mut model, false, false)
            .expect("initial set_hydro_vars");
        if icase == 3 {
            model.override_controls_with("test:mass_utils_eps", "test setup", |__cfg| {
                __cfg.rotation_flag = true;
            }).unwrap();
            apply_uniform_rotation(&mut model, 1.0e-5);
            set_hydro_vars(&mut model, false, false)
                .expect("rot set_hydro_vars");
        }

        let _e_before = total_energy_profile_before_adjust_mass(&model)
            .expect("energy before");
        let _e_eval = eval_total_energy_profile(&model).expect("eval energy");
        let _dm = compute_delta_m(&mut model, dt).expect("compute_delta_m");
        let _flux_probe = find_mass_flux(&vec![Quad::ZERO; model.nz]);
        let _ = (M_SUN, SECYER);

        do_adjust_mass_step(&mut model, dt).expect("do_adjust_mass_step");

        let exp_mstar = from_hex_f64(post[2]);
        let exp_xmstar = from_hex_f64(post[3]);
        let exp_ka: usize = post[4].parse().unwrap();
        let exp_kb: usize = post[5].parse().unwrap();
        let exp_acoustic = from_hex_f64(post[6]);
        let exp_adiabatic = from_hex_f64(post[7]);

        assert_eq!(
            model.mstar.to_bits(),
            exp_mstar.to_bits(),
            "AM_POST mstar case={icase}"
        );
        assert_eq!(
            model.xmstar.to_bits(),
            exp_xmstar.to_bits(),
            "AM_POST xmstar case={icase}"
        );
        assert_eq!(
            model.aux.k_below_const_q, exp_ka,
            "AM_POST ka case={icase}"
        );
        assert_eq!(
            model.aux.k_const_mass + 1,
            exp_kb,
            "AM_POST kb case={icase}"
        );
        assert_eq!(
            model.aux.step_hist.mdot_acoustic_surface.to_bits(),
            exp_acoustic.to_bits(),
            "AM_POST acoustic case={icase}"
        );
        assert_eq!(
            model.aux.step_hist.mdot_adiabatic_surface.to_bits(),
            exp_adiabatic.to_bits(),
            "AM_POST adiabatic case={icase}"
        );

        for row in zone_rows
            .iter()
            .filter(|r| r[1].parse::<usize>().unwrap() == icase)
        {
            let k = row[2].parse::<usize>().unwrap() - 1;
            let exp_q = from_hex_f64(row[3]);
            let exp_dq = from_hex_f64(row[4]);
            let exp_dm = from_hex_f64(row[5]);
            let exp_xa0 = from_hex_f64(row[6]);
            let exp_eps = from_hex_f64(row[7]);
            assert_eq!(
                model.q[k].to_bits(),
                exp_q.to_bits(),
                "AM_ZONE q case={icase} k={k}"
            );
            assert_eq!(
                model.dq[k].to_bits(),
                exp_dq.to_bits(),
                "AM_ZONE dq case={icase} k={k}"
            );
            assert_eq!(
                model.dm[k].to_bits(),
                exp_dm.to_bits(),
                "AM_ZONE dm case={icase} k={k}"
            );
            assert_eq!(
                model.cell_xa(k)[0].to_bits(),
                exp_xa0.to_bits(),
                "AM_ZONE xa[0] case={icase} k={k}"
            );
            assert_eq!(
                model.eps_mdot[k].to_bits(),
                exp_eps.to_bits(),
                "AM_ZONE eps_mdot case={icase} k={k}"
            );
        }
    }
}
