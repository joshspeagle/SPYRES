// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle tests for [`spyres_next_star::wind_mesh`] (`WindMassRule::MesaThreeRegion`,
//! `revise_q_and_dq`, and 3-region homologous column remap) against frozen
//! `spyres_star::mesh::adjust_mass::do_adjust_mass_step` (`#2205`, G12 Option b).

use spyres_const::{M_SUN, SECYER};
use spyres_next_engine::mesh::{MassRate, Mesh};
use spyres_next_engine::state::{
    InnerBoundary, RemapPolicy, SpeciesMajor, State, ZoneField,
};
use spyres_next_num::{CostCounters, Exact};
use spyres_next_star::consts::LN10;
use spyres_next_star::wind_mesh::{
    revise_q_and_dq, AdjustMassControls, WindMassRule, WindMesh,
};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;
use spyres_star::hydro::vars::set_hydro_vars;
use spyres_star::init::zams::load_zams_model;
use spyres_star::mesh::adjust_mass::do_adjust_mass_step;
use spyres_star::{StarControls, StarJobControls};

fn rel_err(got: f64, want: f64) -> f64 {
    if want == 0.0 {
        got.abs()
    } else {
        (got - want).abs() / want.abs()
    }
}

fn synthetic_state(
    nz: usize,
    total_mass: f64,
    dq_pow: f64,
    jump_at: Option<usize>,
) -> State {
    // Power-law exterior spacing: thin outer cells, thicker inner cells.
    let mut raw = Vec::with_capacity(nz);
    let mut s = 0.0_f64;
    for k in 0..nz {
        let u = (k as f64 + 1.0) / (nz as f64);
        let d = u.powf(dq_pow);
        raw.push(d);
        s += d;
    }
    let dm: Vec<f64> = raw.into_iter().map(|d| d / s * total_mass).collect();
    let mut q = 1.0_f64;
    let mut ln_t = Vec::with_capacity(nz);
    for d in &dm {
        let one_minus_q = (1.0 - q).max(1.0e-10);
        let logt = 3.6 + 0.7 * (one_minus_q.log10() + 10.0) / 3.0;
        ln_t.push(logt.clamp(3.5, 7.2) * LN10);
        q -= d / total_mass;
    }
    let mut x = SpeciesMajor::zeros(3, nz);
    for k in 0..nz {
        let inner = jump_at.is_some_and(|j| k > j);
        if inner {
            x.set(0, k, 0.10);
            x.set(1, k, 0.88);
            x.set(2, k, 0.02);
        } else {
            x.set(0, k, 0.70);
            x.set(1, k, 0.28);
            x.set(2, k, 0.02);
        }
    }
    let ln_rho: Vec<f64> = (0..nz).map(|k| -12.0 + 0.02 * (k as f64)).collect();
    let ln_r: Vec<f64> = (0..nz).map(|k| 25.0 - 0.005 * (k as f64)).collect();
    let lum: Vec<f64> = (0..nz).map(|k| 1.0e34 - 1.0e30 * (k as f64)).collect();
    let j_rot: Vec<f64> =
        (0..nz).map(|k| 1.0e15 + 1.0e12 * (k as f64)).collect();
    let vel: Vec<f64> = (0..nz).map(|k| 1.0e2 + (k as f64)).collect();
    let fields = vec![
        ZoneField {
            name: "conserved_test",
            owner: "test",
            policy: RemapPolicy::Conserved,
            values: (0..nz).map(|k| 1.0 + 0.01 * (k as f64)).collect(),
        },
        ZoneField {
            name: "intensive_test",
            owner: "test",
            policy: RemapPolicy::Intensive,
            values: (0..nz).map(|k| 10.0 + (k as f64)).collect(),
        },
        ZoneField {
            name: "lagged_test",
            owner: "test",
            policy: RemapPolicy::Lagged,
            values: (0..nz).map(|k| 20.0 + (k as f64)).collect(),
        },
        ZoneField {
            name: "face_test",
            owner: "test",
            policy: RemapPolicy::FacePoint,
            values: (0..nz).map(|k| 30.0 + (k as f64)).collect(),
        },
    ];
    State {
        ln_rho,
        ln_t,
        ln_r,
        lum,
        x,
        dm,
        inner: InnerBoundary {
            m: 0.0,
            r: 0.0,
            l: 0.0,
        },
        dt: 1.0e10,
        age: 1.0e14,
        model_number: 1,
        vel: Some(vel),
        u: None,
        j_rot: Some(j_rot),
        fields,
    }
}

fn check_revise_invariants(
    st: &State,
    delta_m: f64,
    ctrl: &AdjustMassControls,
) {
    let dom: Vec<usize> = (0..st.n_zones())
        .map(|k| {
            let (mut bi, mut bx) = (0, f64::NEG_INFINITY);
            for s in 0..st.x.n_species() {
                let v = st.x.get(s, k);
                if v > bx {
                    bx = v;
                    bi = s;
                }
            }
            bi
        })
        .collect();
    let rev = revise_q_and_dq(&st.dm, &st.ln_t, &dom, delta_m, ctrl)
        .expect("revise_q_and_dq");
    let nz = st.n_zones();
    let old_m: f64 = st.dm.iter().sum();
    let new_m = old_m + delta_m;
    assert!(rev.k_a >= 4 && rev.k_a < rev.k_b && rev.k_b < nz);
    assert_eq!(rev.k_below_const_q_1based, rev.k_a + 1);
    assert_eq!(rev.k_const_mass_1based, rev.k_b + 1);
    assert_eq!(rev.q.len(), nz);
    assert_eq!(rev.dq.len(), nz);
    assert_eq!(rev.dm_target.len(), nz);
    assert_eq!(rev.q[0], 1.0);
    assert_eq!(rev.dq[nz - 1], rev.q[nz - 1]);
    let sum_dq: f64 = rev.dq.iter().sum();
    assert!(rel_err(sum_dq, 1.0) <= 1.0e-13, "sum_dq={sum_dq}");
    let sum_dm: f64 = rev.dm_target.iter().sum();
    assert!(
        rel_err(sum_dm, new_m) <= 1.0e-13,
        "sum_dm={sum_dm} new_m={new_m}"
    );
    // Inner cells keep constant mass to round-off.
    let inner_err = (rev.k_b..nz)
        .map(|k| rel_err(rev.dm_target[k], st.dm[k]))
        .fold(0.0_f64, f64::max);
    assert!(inner_err <= 1.0e-12, "inner_err={inner_err:e}");
}

#[test]
fn frozen_adjust_mass_step_matches_revise_q_and_dq_for_loss_and_gain() {
    let cases = [
        ("loss_small", -1.0e-7, 1.0e3 * SECYER),
        ("gain_small", 1.0e-7, 1.0e3 * SECYER),
        ("gain_large_expands_kb", 5.0e-5, 2.0e3 * SECYER),
    ];
    for (label, mdot_msun_yr, dt) in cases {
        let mut ctrl = StarControls::default();
        ctrl.zbase = 0.02;
        ctrl.mix_wind.eps_mdot_factor = 0.0;
        let mut fm =
            load_zams_model(ctrl, StarJobControls::default()).expect("zams");
        set_hydro_vars(&mut fm, false, false).expect("set_hydro_vars");

        let nz = fm.nz;
        let dm_before = fm.dm.clone();
        let ln_t_before = fm.ln_t.clone();
        let dom: Vec<usize> = (0..nz)
            .map(|k| {
                let row = fm.cell_xa(k);
                let (mut bi, mut bx) = (0, f64::NEG_INFINITY);
                for (j, &x) in row.iter().enumerate() {
                    if x > bx {
                        bx = x;
                        bi = j;
                    }
                }
                bi
            })
            .collect();
        let mstar_dot = mdot_msun_yr * M_SUN / SECYER;
        let delta_m = mstar_dot * dt;
        fm.mstar_dot = mstar_dot;

        let rev = revise_q_and_dq(
            &dm_before,
            &ln_t_before,
            &dom,
            delta_m,
            &AdjustMassControls::default(),
        )
        .expect("revise_q_and_dq");

        do_adjust_mass_step(&mut fm, dt).expect("frozen do_adjust_mass_step");

        // Guard 1-based vs 0-based indexing trap explicitly.
        assert_eq!(
            rev.k_below_const_q_1based, fm.aux.k_below_const_q,
            "{label}: k_below_const_q mismatch"
        );
        assert_eq!(
            rev.k_b, fm.aux.k_const_mass,
            "{label}: 0-based k_const_mass mismatch"
        );
        let (worst_k, max_dm_err) = (0..nz)
            .map(|k| (k, rel_err(rev.dm_target[k], fm.dm[k])))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        let max_dm_err_non_center = (0..(nz - 1))
            .map(|k| rel_err(rev.dm_target[k], fm.dm[k]))
            .fold(0.0_f64, f64::max);
        let max_abs_dq_err = (0..nz)
            .map(|k| (rev.dq[k] - fm.dq[k]).abs())
            .fold(0.0_f64, f64::max);
        let max_abs_q_err = (0..nz)
            .map(|k| (rev.q[k] - fm.q[k]).abs())
            .fold(0.0_f64, f64::max);
        let center_dm_vs_m =
            (rev.dm_target[nz - 1] - fm.dm[nz - 1]).abs() / fm.xmstar;
        eprintln!(
            "{label}: nz={nz} ka={} kb={} worst_k={worst_k} dm_err_non_ctr={max_dm_err_non_center:e} dm_err_all={max_dm_err:e} abs_dq={max_abs_dq_err:e} abs_q={max_abs_q_err:e} ctr_dm_over_M={center_dm_vs_m:e}",
            rev.k_a, rev.k_b,
        );
        // `dq[nz-1] = q[nz-1] = 1 - sum(dq[0..nz-1])` amplifies `O(1e-14)`
        // left-to-right sum rounding by `1 / q[nz-1]` (~1e-7 rel at
        // q_center = 3.9e-8); check tight rel error on 0..nz-1 and tight abs
        // error over the full 0..nz star.
        assert!(
            max_dm_err_non_center <= 1.0e-12,
            "{label}: max_dm_err_non_center={max_dm_err_non_center:e}"
        );
        assert!(
            max_abs_dq_err <= 5.0e-14,
            "{label}: max_abs_dq_err={max_abs_dq_err:e}"
        );
        assert!(
            max_abs_q_err <= 5.0e-14,
            "{label}: max_abs_q_err={max_abs_q_err:e}"
        );
        assert!(
            center_dm_vs_m <= 5.0e-14,
            "{label}: center_dm_vs_m={center_dm_vs_m:e}"
        );
    }
}

#[test]
fn composition_boundary_early_stop_backs_up_kb_by_five() {
    // Choose delta_m so qfrac sits in (0.50, 0.67] at the composition boundary
    // while kb - ka > 10, triggering the backup by 5 cells (`adjust_mass.f90:753`).
    let st = synthetic_state(120, 1.0 * M_SUN, 4.0, Some(60));
    let dom: Vec<usize> =
        (0..st.n_zones()).map(|k| usize::from(k > 60)).collect();
    let old_m: f64 = st.dm.iter().sum();
    let ctrl = AdjustMassControls {
        min_q_for_k_below_const_q: 0.9999,
        max_q_for_k_below_const_q: 1.0,
        max_logt_for_k_below_const_q: 10.0,
        min_q_for_k_const_mass: 0.999,
        max_q_for_k_const_mass: 1.0,
        max_logt_for_k_const_mass: 10.0,
    };
    // Find a loss size whose qfrac at k=60 lies in (0.50, 0.67].
    let base = revise_q_and_dq(&st.dm, &st.ln_t, &dom, -1.0e-6 * old_m, &ctrl)
        .expect("base");
    let xq_a: f64 = st.dm[..base.k_a].iter().sum::<f64>() / old_m;
    let xq_60: f64 = st.dm[..60].iter().sum::<f64>() / old_m;
    assert!(60 - base.k_a > 10, "need kb - ka > 10, got ka={}", base.k_a);
    let target_qf = 0.58;
    let frac = (target_qf * (xq_60 - xq_a) + xq_a - xq_60) / (1.0 - xq_60);
    let delta_m = frac * old_m;
    assert!(delta_m < 0.0, "expected negative delta_m, got {delta_m}");

    let rev = revise_q_and_dq(&st.dm, &st.ln_t, &dom, delta_m, &ctrl)
        .expect("revise with boundary");
    assert_eq!(rev.k_b, 55, "expected k_b backed up from 60 to 55");
    assert!(
        rev.qfrac > 0.50 && rev.qfrac <= 0.67,
        "expected qfrac in (0.50, 0.67], got {}",
        rev.qfrac
    );

    // Exact parity against frozen `do_adjust_mass_step` on the same
    // composition-jump model (verifying `k_a`, `k_b - 5` backup, `dq`, `q`,
    // `dm_target`, and `frac_sub1` match verbatim).
    {
        let cat = spyres_chem::NuclideCatalog::default();
        let chem_id: Vec<usize> =
            ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"]
                .iter()
                .map(|n| cat.get_nuclide_index(n).expect(n))
                .collect();
        let ns = chem_id.len();
        let mut fctrl = StarControls::default();
        fctrl.zbase = 0.02;
        fctrl.mix_wind.eps_mdot_factor = 0.0;
        fctrl.mix_wind.min_q_for_k_below_const_q =
            ctrl.min_q_for_k_below_const_q;
        fctrl.mix_wind.max_q_for_k_below_const_q =
            ctrl.max_q_for_k_below_const_q;
        fctrl.mix_wind.max_logt_for_k_below_const_q =
            ctrl.max_logt_for_k_below_const_q;
        fctrl.mix_wind.min_q_for_k_const_mass = ctrl.min_q_for_k_const_mass;
        fctrl.mix_wind.max_q_for_k_const_mass = ctrl.max_q_for_k_const_mass;
        fctrl.mix_wind.max_logt_for_k_const_mass =
            ctrl.max_logt_for_k_const_mass;
        fctrl.mix_wind.min_star_mass_for_loss = 0.0;
        let nz = st.n_zones();
        let mut fm = spyres_star::StarModel::new(
            nz,
            chem_id,
            StarJobControls::default(),
            fctrl,
        );
        fm.xmstar = old_m;
        fm.mstar = old_m;
        fm.m_center = 0.0;
        fm.r_center = 0.0;
        fm.dm.clone_from(&st.dm);
        fm.dq = st.dm.iter().map(|d| d / old_m).collect();
        let mut sum_dq = 0.0_f64;
        for k in 0..nz {
            fm.q[k] = 1.0 - sum_dq;
            sum_dq += fm.dq[k];
            fm.ln_t[k] = st.ln_t[k];
            fm.lnd[k] = st.ln_rho[k];
            fm.ln_r[k] = st.ln_r[k];
            fm.rho[k] = st.ln_rho[k].exp();
            fm.t[k] = st.ln_t[k].exp();
            fm.r[k] = st.ln_r[k].exp();
            fm.rmid[k] = fm.r[k];
            fm.lum[k] = st.lum[k];
            fm.energy[k] = 1.0e14;
            fm.peos[k] = 1.0e12;
            fm.cp[k] = 1.0e8;
            fm.grada[k] = 0.4;
            fm.gradt[k] = 0.4;
            fm.xa[k * ns] = st.x.get(0, k); // h1
            fm.xa[k * ns + 2] = st.x.get(1, k); // he4
            fm.xa[k * ns + 3] = st.x.get(2, k); // c12
        }
        fm.set_m_and_dm();
        fm.m_grav.clone_from(&fm.m);
        fm.mstar_dot = delta_m; // dt = 1.0 s -> dm = delta_m
        do_adjust_mass_step(&mut fm, 1.0).expect("frozen boundary backup");
        assert_eq!(
            rev.k_below_const_q_1based, fm.aux.k_below_const_q,
            "k_below_const_q mismatch"
        );
        assert_eq!(rev.k_b, fm.aux.k_const_mass, "0-based k_const_mass");
        assert_eq!(rev.k_b, 55);
        let max_dm = (0..nz)
            .map(|k| rel_err(rev.dm_target[k], fm.dm[k]))
            .fold(0.0_f64, f64::max);
        let max_dq = (0..nz)
            .map(|k| (rev.dq[k] - fm.dq[k]).abs())
            .fold(0.0_f64, f64::max);
        let max_q = (0..nz)
            .map(|k| (rev.q[k] - fm.q[k]).abs())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "comp_boundary_backup: ka={} kb={} qf={:.12e} max_dm_rel={max_dm:e} max_dq_abs={max_dq:e} max_q_abs={max_q:e}",
            rev.k_a, rev.k_b, rev.qfrac
        );
        assert!(max_dm <= 1.0e-12, "max_dm={max_dm:e}");
        assert!(max_dq <= 5.0e-14, "max_dq={max_dq:e}");
        assert!(max_q <= 5.0e-14, "max_q={max_q:e}");
    }

    // Also run WindMesh::change_mass and verify global mass, species, and MassMap.
    let mut state = st;
    let old = state.clone();
    let mut mesh = WindMesh::new(false)
        .with_rule(WindMassRule::MesaThreeRegion)
        .with_adjust_mass_controls(ctrl);
    let rate = MassRate {
        mdot: -1.0,
        accreted_x: vec![0.70, 0.28, 0.02],
        accreted_j: 0.0,
    };
    let mut work = CostCounters::default();
    let _term = <WindMesh as Mesh<Exact>>::change_mass(
        &mut mesh, &mut state, delta_m, &rate, &mut work,
    )
    .expect("change_mass with boundary backup");
    let map = <WindMesh as Mesh<Exact>>::take_mass_map(&mut mesh).expect("map");
    let m_new: f64 = state.dm.iter().sum();
    assert!(
        rel_err(m_new, old_m + delta_m) <= 1.0e-13,
        "total mass: got={m_new:e} want={:e}",
        old_m + delta_m
    );
    // Species mass conservation across boundary backup (only surface lost).
    let mut lost_x = [0.0_f64; 3];
    let mut cut = -delta_m;
    for k in 0..old.n_zones() {
        if cut <= 0.0 {
            break;
        }
        let take = cut.min(old.dm[k]);
        for (s, lx) in lost_x.iter_mut().enumerate() {
            *lx += take * old.x.get(s, k);
        }
        cut -= take;
    }
    for (s, &lx) in lost_x.iter().enumerate() {
        let s_old: f64 = (0..old.n_zones())
            .map(|k| old.dm[k] * old.x.get(s, k))
            .sum();
        let s_new: f64 = (0..state.n_zones())
            .map(|k| state.dm[k] * state.x.get(s, k))
            .sum();
        assert!(
            rel_err(s_new, s_old - lx) <= 1.0e-13,
            "species {s}: got={s_new:e} want={:e}",
            s_old - lx
        );
    }
    let max_map_err = (0..map.region)
        .map(|k| {
            let s: f64 = map.pieces[map.starts[k]..map.starts[k + 1]]
                .iter()
                .map(|&(_, m)| m)
                .sum();
            rel_err(s, state.dm[k])
        })
        .fold(0.0_f64, f64::max);
    assert!(max_map_err <= 1.0e-14, "max_map_err={max_map_err:e}");
}

#[test]
fn extreme_negative_delta_m_refuses_non_positive_qfrac() {
    let st = synthetic_state(40, 1.0 * M_SUN, 3.0, None);
    let old_m: f64 = st.dm.iter().sum();
    let dom = vec![0_usize; st.n_zones()];
    // Loss nearly equal to total mass leaves xq_b_new <= xq_a even at nz - 1.
    let err = revise_q_and_dq(
        &st.dm,
        &st.ln_t,
        &dom,
        -0.999999 * old_m,
        &AdjustMassControls::default(),
    )
    .expect_err("expected refusal for non-positive qfrac");
    assert!(
        err.to_string().contains("qfrac"),
        "expected qfrac refusal, got: {err}"
    );
}

#[test]
fn large_envelope_scales_conserve_mass_species_and_keep_interior_exact() {
    let cases = [
        (1770, 1.857 * M_SUN, -8.573e-6),
        (805, 1.500 * M_SUN, -4.203e-8),
    ];
    let ctrl = AdjustMassControls::default();
    for (nz, mass, frac) in cases {
        let mut st = synthetic_state(nz, mass, 6.0, None);
        let old = st.clone();
        let dm = frac * mass;
        check_revise_invariants(&st, dm, &ctrl);

        let mut mesh =
            WindMesh::new(false).with_rule(WindMassRule::MesaThreeRegion);
        let rate = MassRate {
            mdot: -1.0,
            accreted_x: vec![0.70, 0.28, 0.02],
            accreted_j: 0.0,
        };
        let mut work = CostCounters::default();
        let _term = <WindMesh as Mesh<Exact>>::change_mass(
            &mut mesh, &mut st, dm, &rate, &mut work,
        )
        .expect("change_mass");
        let rev = mesh.take_revised_mesh().expect("revised mesh");
        let map = <WindMesh as Mesh<Exact>>::take_mass_map(&mut mesh)
            .expect("mass map");

        assert!(rev.k_a < rev.k_b && rev.k_b < nz);
        assert_eq!(map.region, rev.k_b);
        assert!(
            rev.qfrac > 0.67 && rev.qfrac < 1.50,
            "nz={nz}: qfrac={}",
            rev.qfrac
        );
        // Uniform outer composition stays bit-for-bit unchanged.
        for k in 0..rev.k_b {
            for s in 0..st.x.n_species() {
                assert_eq!(st.x.get(s, k).to_bits(), old.x.get(s, k).to_bits());
            }
        }
        // MassMap piece sums match new dm[k] to round-off.
        let max_map_err = (0..map.region)
            .map(|k| {
                let s: f64 = map.pieces[map.starts[k]..map.starts[k + 1]]
                    .iter()
                    .map(|&(_, m)| m)
                    .sum();
                rel_err(s, st.dm[k])
            })
            .fold(0.0_f64, f64::max);
        assert!(max_map_err <= 1.0e-14, "max_map_err={max_map_err:e}");
        // Interior cells remain bit-for-bit identical.
        for k in rev.k_b..nz {
            assert_eq!(st.dm[k].to_bits(), old.dm[k].to_bits());
            assert_eq!(st.ln_t[k].to_bits(), old.ln_t[k].to_bits());
            assert_eq!(st.ln_rho[k].to_bits(), old.ln_rho[k].to_bits());
        }
    }
}

#[test]
fn accretion_conserves_species_j_rot_and_keeps_homologous_structure() {
    let mut st = synthetic_state(120, 1.0 * M_SUN, 4.0, None);
    let old = st.clone();
    let dm = 1.0e-4 * M_SUN;
    let rate = MassRate {
        mdot: 1.0,
        accreted_x: vec![0.40, 0.58, 0.02],
        accreted_j: 5.0e16,
    };
    let mut mesh =
        WindMesh::new(false).with_rule(WindMassRule::MesaThreeRegion);
    let mut work = CostCounters::default();
    let _term = <WindMesh as Mesh<Exact>>::change_mass(
        &mut mesh, &mut st, dm, &rate, &mut work,
    )
    .expect("accretion change_mass");
    let rev = mesh.take_revised_mesh().expect("revised");
    let map = <WindMesh as Mesh<Exact>>::take_mass_map(&mut mesh).expect("map");
    assert_eq!(map.region, rev.k_b);

    // Total species mass = old + dm * accreted_x.
    for s in 0..st.x.n_species() {
        let m_old: f64 = (0..old.n_zones())
            .map(|k| old.dm[k] * old.x.get(s, k))
            .sum();
        let m_new: f64 =
            (0..st.n_zones()).map(|k| st.dm[k] * st.x.get(s, k)).sum();
        let want = m_old + dm * rate.accreted_x[s];
        assert!(
            rel_err(m_new, want) <= 1.0e-13,
            "species {s}: got={m_new:e} want={want:e}"
        );
    }
    // Total angular momentum = old + dm * accreted_j.
    let j_old: f64 = old
        .dm
        .iter()
        .zip(old.j_rot.as_deref().unwrap())
        .map(|(m, j)| m * j)
        .sum();
    let j_new: f64 = st
        .dm
        .iter()
        .zip(st.j_rot.as_deref().unwrap())
        .map(|(m, j)| m * j)
        .sum();
    assert!(rel_err(j_new, j_old + dm * rate.accreted_j) <= 1.0e-13);

    // Conserved field integrates cleanly; Intensive/Lagged/FacePoint/structure stay homologous.
    let c_old: f64 = old
        .dm
        .iter()
        .zip(&old.fields[0].values)
        .map(|(m, v)| m * v)
        .sum();
    let c_new: f64 = st
        .dm
        .iter()
        .zip(&st.fields[0].values)
        .map(|(m, v)| m * v)
        .sum();
    assert!(rel_err(c_new, c_old + dm * old.fields[0].values[0]) <= 1.0e-13);
    for k in 0..st.n_zones() {
        assert_eq!(st.ln_rho[k].to_bits(), old.ln_rho[k].to_bits());
        assert_eq!(st.ln_t[k].to_bits(), old.ln_t[k].to_bits());
        assert_eq!(st.ln_r[k].to_bits(), old.ln_r[k].to_bits());
        assert_eq!(st.lum[k].to_bits(), old.lum[k].to_bits());
        assert_eq!(
            st.vel.as_ref().unwrap()[k].to_bits(),
            old.vel.as_ref().unwrap()[k].to_bits()
        );
        for fi in 1..4 {
            assert_eq!(
                st.fields[fi].values[k].to_bits(),
                old.fields[fi].values[k].to_bits()
            );
        }
    }
    // Surface H1 moves toward accreted 0.40.
    assert!(st.x.get(0, 0) < old.x.get(0, 0));
}

#[test]
fn edge_cases_and_thick_layer_default_invariance() {
    let mut mesh_default = WindMesh::default();
    assert_eq!(mesh_default.rule, WindMassRule::ThickLayer);
    let mut work = CostCounters::default();
    let rate = MassRate {
        mdot: -1.0,
        accreted_x: vec![0.70, 0.28, 0.02],
        accreted_j: 0.0,
    };

    // ThickLayer refuses gains and leaves dm == 0 untouched.
    let mut st = synthetic_state(40, 1.0 * M_SUN, 3.0, None);
    let old_dm = st.dm.clone();
    <WindMesh as Mesh<Exact>>::change_mass(
        &mut mesh_default,
        &mut st,
        0.0,
        &rate,
        &mut work,
    )
    .expect("zero dm ok");
    assert_eq!(st.dm, old_dm);
    assert!(<WindMesh as Mesh<Exact>>::change_mass(
        &mut mesh_default,
        &mut st,
        1.0e20,
        &rate,
        &mut work,
    )
    .is_err());

    // MesaThreeRegion refusals: nz < 6, dm <= -M, NaN/inf dm, bad accreted_x.
    let mut mesh3 =
        WindMesh::new(false).with_rule(WindMassRule::MesaThreeRegion);
    let tiny = synthetic_state(5, 1.0 * M_SUN, 1.0, None);
    assert!(revise_q_and_dq(
        &tiny.dm,
        &tiny.ln_t,
        &[0; 5],
        -1.0e20,
        &AdjustMassControls::default(),
    )
    .is_err());
    assert!(revise_q_and_dq(
        &st.dm,
        &st.ln_t,
        &vec![0; st.n_zones()],
        -1.0 * M_SUN,
        &AdjustMassControls::default(),
    )
    .is_err());
    assert!(revise_q_and_dq(
        &st.dm,
        &st.ln_t,
        &vec![0; st.n_zones()],
        f64::NAN,
        &AdjustMassControls::default(),
    )
    .is_err());
    let bad_rate = MassRate {
        mdot: 1.0,
        accreted_x: vec![0.5, 0.2],
        accreted_j: 0.0,
    };
    assert!(<WindMesh as Mesh<Exact>>::change_mass(
        &mut mesh3, &mut st, 1.0e25, &bad_rate, &mut work,
    )
    .is_err());
    // dm == 0 clears cached map/revised mesh.
    <WindMesh as Mesh<Exact>>::change_mass(
        &mut mesh3, &mut st, 0.0, &rate, &mut work,
    )
    .expect("zero dm 3-region");
    assert!(mesh3.take_revised_mesh().is_none());
    assert!(<WindMesh as Mesh<Exact>>::take_mass_map(&mut mesh3).is_none());
}

#[test]
fn three_region_and_thick_layer_smoke_on_toy_zams() {
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let base = zams_model::<Exact>(&toy).expect("toy zams").state;
    let total_m: f64 = base.dm.iter().sum();
    let dm = -1.0e-6 * total_m;
    let rate = MassRate {
        mdot: -1.0,
        accreted_x: vec![0.70, 0.28, 0.02],
        accreted_j: 0.0,
    };
    let mut work = CostCounters::default();

    let mut s_thick = base.clone();
    let mut thick = WindMesh::new(false);
    <WindMesh as Mesh<Exact>>::change_mass(
        &mut thick,
        &mut s_thick,
        dm,
        &rate,
        &mut work,
    )
    .expect("thick layer");
    let m_thick: f64 = s_thick.dm.iter().sum();
    assert!(rel_err(m_thick, total_m + dm) <= 1.0e-13);

    let mut s_mesa = base.clone();
    let mut mesa =
        WindMesh::new(false).with_rule(WindMassRule::MesaThreeRegion);
    <WindMesh as Mesh<Exact>>::change_mass(
        &mut mesa,
        &mut s_mesa,
        dm,
        &rate,
        &mut work,
    )
    .expect("mesa three region");
    let rev = mesa.take_revised_mesh().expect("revised mesh");
    let map = <WindMesh as Mesh<Exact>>::take_mass_map(&mut mesa).expect("map");
    let m_mesa: f64 = s_mesa.dm.iter().sum();
    assert!(rel_err(m_mesa, total_m + dm) <= 1.0e-13);
    assert_eq!(map.region, rev.k_b);
    for k in rev.k_b..base.n_zones() {
        assert_eq!(s_mesa.dm[k].to_bits(), base.dm[k].to_bits());
    }
}
