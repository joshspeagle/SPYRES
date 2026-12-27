// SPDX-License-Identifier: GPL-3.0-or-later
//! Frozen `Quad` oracle tests for [`spyres_next_star::eps_mdot`]
//! (`#2205`, G12 Step 2a).

#![allow(clippy::cast_precision_loss)]

use spyres_chem::NuclideCatalog;
use spyres_const::{M_SUN, SECYER};
use spyres_math::{exp10, Quad};
use spyres_next_num::dd::Dd;
use spyres_next_star::eps_mdot::{
    eval_eps_mdot, find_mass_flux, total_energy_profile, AdjustMassRegions,
    EpsMdotInputs,
};
use spyres_star::mesh::eps_mdot::{
    calculate_eps_mdot as ref_calculate_eps_mdot,
    eval_total_energy_profile as ref_eval_total_energy_profile,
    find_mass_flux as ref_find_mass_flux, AdjustMassRecord,
};
use spyres_star::{StarControls, StarJobControls, StarModel};

const REL_TOL: f64 = 1.0e-13;

struct CaseSpec {
    tag: &'static str,
    nz: usize,
    mstar_dot_msun_yr: f64,
    dt_yr: f64,
    k_below_const_q: usize,
    k_const_mass: usize,
    eps_mdot_factor: f64,
    leak_factor: f64,
    nonunit_leak: bool,
}

fn rel_err(got: f64, expected: f64) -> f64 {
    if expected == 0.0 {
        return got.abs();
    }
    (got - expected).abs() / expected.abs()
}

fn build_case(
    spec: &CaseSpec,
) -> (
    StarModel,
    AdjustMassRecord,
    AdjustMassRegions,
    Vec<f64>,
    f64,
) {
    let nz = spec.nz;
    let cat = NuclideCatalog::builtin_ref();
    let chem_id = vec![
        cat.get_nuclide_index("h1").expect("h1"),
        cat.get_nuclide_index("he4").expect("he4"),
    ];
    let mut sc = StarControls::default();
    sc.mix_wind.eps_mdot_factor = spec.eps_mdot_factor;
    sc.mix_wind.eps_mdot_leak_frac_factor = spec.leak_factor;
    let mut m = StarModel::new(nz, chem_id, StarJobControls::default(), sc);
    m.mstar_dot = spec.mstar_dot_msun_yr * M_SUN / SECYER;
    let dt = spec.dt_yr * SECYER;
    let delta_m = m.mstar_dot * dt;

    // Graded cell masses (surface thin, interior thick ~1e-2 Msun).
    let mut dm_before: Vec<f64> = (0..nz)
        .map(|k| exp10(-8.0 + 6.0 * (k as f64) / ((nz - 1) as f64)))
        .collect();
    let sum_raw: f64 = dm_before.iter().sum();
    for v in &mut dm_before {
        *v *= M_SUN / sum_raw;
    }

    let outer_mass: f64 = dm_before[..(spec.k_below_const_q - 1)].iter().sum();
    let mid_mass: f64 = dm_before
        [(spec.k_below_const_q - 1)..(spec.k_const_mass - 1)]
        .iter()
        .sum();
    let outer_frac_sub1 = 0.6 * delta_m / outer_mass;
    let mid_frac_sub1 = if mid_mass > 0.0 {
        0.4 * delta_m / mid_mass
    } else {
        0.0
    };
    let inner_frac_sub1 = 0.0;

    let mut dm_after = vec![0.0_f64; nz];
    for k in 0..nz {
        let j = k + 1;
        let frac = if j < spec.k_below_const_q {
            outer_frac_sub1
        } else if j < spec.k_const_mass {
            mid_frac_sub1
        } else {
            inner_frac_sub1
        };
        dm_after[k] = (Quad::from(dm_before[k])
            * (Quad::ONE + Quad::from(frac)))
        .to_f64();
    }

    m.dm.clone_from(&dm_after);
    m.mstar = dm_after.iter().sum();
    m.xmstar = m.mstar;
    for k in 0..nz {
        let x = (k as f64) / ((nz - 1) as f64);
        m.rho[k] = exp10(-7.0 + 8.0 * x);
        m.t[k] = exp10(4.0 + 3.0 * x);
        m.peos[k] = exp10(5.0 + 12.0 * x);
        m.cp[k] = 1.5e8 + 2.0e8 * x;
        m.grada[k] = 0.4;
        m.gradt[k] = if spec.nonunit_leak {
            0.1 + 0.1 * x
        } else {
            0.4
        };
        m.lum[k] = if spec.nonunit_leak {
            1.0e28 * (1.0 + x)
        } else {
            1.0e35 * (1.0 + 0.5 * x)
        };
        m.energy[k] = 1.0e12 + 1.0e15 * x;
        m.r[k] = 1.0e11 * (1.0 - 0.8 * x);
        m.cell_xa_mut(k)[0] = 0.7;
        m.cell_xa_mut(k)[1] = 0.3;
    }

    let after = ref_eval_total_energy_profile(&m).expect("after energy");
    let total_energy_profile_before: Vec<f64> = (0..nz)
        .map(|k| {
            let e_spec = after[k] / dm_after[k]
                * (1.0 - 1.0e-3 * (k as f64 / nz as f64));
            e_spec * dm_before[k]
        })
        .collect();

    let frozen_rec = AdjustMassRecord {
        dm_before: dm_before.clone(),
        total_energy_profile_before: total_energy_profile_before.clone(),
        outer_frac_sub1,
        mid_frac_sub1,
        inner_frac_sub1,
        k_below_const_q: spec.k_below_const_q,
        k_const_mass: spec.k_const_mass,
    };
    let next_reg = AdjustMassRegions {
        dm_before,
        total_energy_profile_before,
        outer_frac_sub1,
        mid_frac_sub1,
        inner_frac_sub1,
        k_below_const_q: spec.k_below_const_q,
        k_const_mass: spec.k_const_mass,
    };
    (m, frozen_rec, next_reg, after, dt)
}

fn check_case(spec: &CaseSpec) -> (f64, f64) {
    let (mut m, frozen_rec, next_reg, after, dt) = build_case(spec);
    let inp = EpsMdotInputs {
        dm_after: &m.dm,
        peos: &m.peos,
        rho: &m.rho,
        t: &m.t,
        cp: &m.cp,
        grada: &m.grada,
        gradt: &m.gradt,
        lum: &m.lum,
        total_energy_profile_after: &after,
        regions: &next_reg,
        mstar_dot: m.mstar_dot,
        dt,
        eps_mdot_factor: spec.eps_mdot_factor,
        eps_mdot_leak_frac_factor: spec.leak_factor,
    };
    let got = eval_eps_mdot(&inp).expect("eval_eps_mdot");
    let exp_surf = ref_calculate_eps_mdot(&mut m, &frozen_rec, dt)
        .expect("ref calculate_eps_mdot");
    assert_eq!(got.eps_mdot.len(), m.eps_mdot.len(), "{}", spec.tag);

    let mut worst_rel = 0.0_f64;
    let mut worst_abs = 0.0_f64;
    for (k, (&g, &e)) in got.eps_mdot.iter().zip(&m.eps_mdot).enumerate() {
        let ae = (g - e).abs();
        let re = rel_err(g, e);
        worst_abs = worst_abs.max(ae);
        worst_rel = worst_rel.max(re);
        assert!(
            re <= REL_TOL,
            "{}[{k}]: got={g:.17e}, exp={e:.17e}, rel={re:.3e} > {REL_TOL:.3e}",
            spec.tag
        );
    }
    let acoustic_rel =
        rel_err(got.mdot_acoustic_surface, exp_surf.mdot_acoustic_surface);
    let adiabatic_rel =
        rel_err(got.mdot_adiabatic_surface, exp_surf.mdot_adiabatic_surface);
    worst_rel = worst_rel.max(acoustic_rel).max(adiabatic_rel);
    assert!(
        acoustic_rel <= REL_TOL,
        "{} acoustic: got={:.17e}, exp={:.17e}, rel={acoustic_rel:.3e}",
        spec.tag,
        got.mdot_acoustic_surface,
        exp_surf.mdot_acoustic_surface
    );
    assert!(
        adiabatic_rel <= REL_TOL,
        "{} adiabatic: got={:.17e}, exp={:.17e}, rel={adiabatic_rel:.3e}",
        spec.tag,
        got.mdot_adiabatic_surface,
        exp_surf.mdot_adiabatic_surface
    );
    (worst_rel, worst_abs)
}

#[test]
fn find_mass_flux_dd_matches_frozen_quad_to_1e15() {
    let changes = [-1.0e24_f64, 1.5e24, -1.0e20, -2.5e18, 1.234_567e12];
    let q_in: Vec<Quad> = changes.iter().copied().map(Quad::from).collect();
    let d_in: Vec<Dd> = changes.iter().copied().map(Dd::from_f64).collect();
    let ref_f = ref_find_mass_flux(&q_in);
    let got_f = find_mass_flux(&d_in);
    assert_eq!(got_f.len(), ref_f.len());
    for (i, (&g, &e)) in got_f.iter().zip(&ref_f).enumerate() {
        let re = rel_err(g.to_f64(), e.to_f64());
        assert!(re <= 1.0e-15, "flux[{i}]: rel={re:.3e}");
    }
    assert_eq!(got_f[changes.len()], Dd::ZERO);
}

#[test]
fn eval_eps_mdot_matches_frozen_quad_across_regimes() {
    let specs = [
        CaseSpec {
            tag: "strong_loss",
            nz: 24,
            mstar_dot_msun_yr: -1.0e-5,
            dt_yr: 1.0,
            k_below_const_q: 8,
            k_const_mass: 16,
            eps_mdot_factor: 1.0,
            leak_factor: 1.0,
            nonunit_leak: false,
        },
        CaseSpec {
            tag: "gentle_loss_cancel",
            nz: 24,
            mstar_dot_msun_yr: -1.0e-12,
            dt_yr: 1.0,
            k_below_const_q: 8,
            k_const_mass: 18,
            eps_mdot_factor: 1.0,
            leak_factor: 1.0,
            nonunit_leak: false,
        },
        CaseSpec {
            tag: "accretion_full_leak",
            nz: 24,
            mstar_dot_msun_yr: 1.0e-7,
            dt_yr: 1.0,
            k_below_const_q: 8,
            k_const_mass: 16,
            eps_mdot_factor: 1.0,
            leak_factor: 1.0,
            nonunit_leak: false,
        },
        CaseSpec {
            tag: "accretion_partial_leak",
            nz: 24,
            mstar_dot_msun_yr: 1.0e-7,
            dt_yr: 1.0,
            k_below_const_q: 8,
            k_const_mass: 16,
            eps_mdot_factor: 1.0,
            leak_factor: 1.0,
            nonunit_leak: true,
        },
        CaseSpec {
            tag: "loss_partial_leak",
            nz: 24,
            mstar_dot_msun_yr: -1.0e-5,
            dt_yr: 1.0,
            k_below_const_q: 8,
            k_const_mass: 16,
            eps_mdot_factor: 1.0,
            leak_factor: 1.0,
            nonunit_leak: true,
        },
        CaseSpec {
            tag: "alt_regions",
            nz: 24,
            mstar_dot_msun_yr: -1.0e-6,
            dt_yr: 10.0,
            k_below_const_q: 4,
            k_const_mass: 22,
            eps_mdot_factor: 1.0,
            leak_factor: 0.5,
            nonunit_leak: true,
        },
        CaseSpec {
            tag: "factor_half",
            nz: 24,
            mstar_dot_msun_yr: -1.0e-5,
            dt_yr: 1.0,
            k_below_const_q: 8,
            k_const_mass: 16,
            eps_mdot_factor: 0.5,
            leak_factor: 1.0,
            nonunit_leak: false,
        },
    ];
    for spec in &specs {
        let (wr, wa) = check_case(spec);
        eprintln!("{}: worst_rel={wr:.3e} worst_abs={wa:.3e}", spec.tag);
    }
}

#[test]
fn eval_eps_mdot_zero_factor_and_zero_mdot_are_exact_zero() {
    // eps_mdot_factor = 0.0 yields exact 0.0 everywhere.
    let zero_fac = CaseSpec {
        tag: "factor_zero",
        nz: 12,
        mstar_dot_msun_yr: -1.0e-5,
        dt_yr: 1.0,
        k_below_const_q: 4,
        k_const_mass: 8,
        eps_mdot_factor: 0.0,
        leak_factor: 1.0,
        nonunit_leak: false,
    };
    let (mut m0, frozen_zero, next_zero, after0, dt0) = build_case(&zero_fac);
    let out0 = eval_eps_mdot(&EpsMdotInputs {
        dm_after: &m0.dm,
        peos: &m0.peos,
        rho: &m0.rho,
        t: &m0.t,
        cp: &m0.cp,
        grada: &m0.grada,
        gradt: &m0.gradt,
        lum: &m0.lum,
        total_energy_profile_after: &after0,
        regions: &next_zero,
        mstar_dot: m0.mstar_dot,
        dt: dt0,
        eps_mdot_factor: 0.0,
        eps_mdot_leak_frac_factor: 1.0,
    })
    .expect("factor zero");
    ref_calculate_eps_mdot(&mut m0, &frozen_zero, dt0)
        .expect("ref factor zero");
    assert!(out0.eps_mdot.iter().all(|&v| v == 0.0));
    assert!(m0.eps_mdot.iter().all(|&v| v == 0.0));

    // mstar_dot = 0.0 yields exact 0.0 everywhere.
    let zero_mdot = CaseSpec {
        mstar_dot_msun_yr: 0.0,
        eps_mdot_factor: 1.0,
        ..zero_fac
    };
    let (m_z, _frozen_z, next_z, after_z, dt_z) = build_case(&zero_mdot);
    let out_z = eval_eps_mdot(&EpsMdotInputs {
        dm_after: &m_z.dm,
        peos: &m_z.peos,
        rho: &m_z.rho,
        t: &m_z.t,
        cp: &m_z.cp,
        grada: &m_z.grada,
        gradt: &m_z.gradt,
        lum: &m_z.lum,
        total_energy_profile_after: &after_z,
        regions: &next_z,
        mstar_dot: 0.0,
        dt: dt_z,
        eps_mdot_factor: 1.0,
        eps_mdot_leak_frac_factor: 1.0,
    })
    .expect("zero mstar_dot");
    assert!(out_z.eps_mdot.iter().all(|&v| v == 0.0));
    assert_eq!(out_z.mdot_acoustic_surface, 0.0);
    assert_eq!(out_z.mdot_adiabatic_surface, 0.0);
}

#[test]
fn eval_eps_mdot_refuses_nonpositive_or_nonfinite_dt_when_mdot_nonzero() {
    let spec = CaseSpec {
        tag: "bad_dt",
        nz: 24,
        mstar_dot_msun_yr: -1.0e-7,
        dt_yr: 1.0,
        k_below_const_q: 4,
        k_const_mass: 10,
        eps_mdot_factor: 1.0,
        leak_factor: 1.0,
        nonunit_leak: false,
    };
    let (m, _frozen, next, after, _dt) = build_case(&spec);
    for bad_dt in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = eval_eps_mdot(&EpsMdotInputs {
            dm_after: &m.dm,
            peos: &m.peos,
            rho: &m.rho,
            t: &m.t,
            cp: &m.cp,
            grada: &m.grada,
            gradt: &m.gradt,
            lum: &m.lum,
            total_energy_profile_after: &after,
            regions: &next,
            mstar_dot: m.mstar_dot,
            dt: bad_dt,
            eps_mdot_factor: 1.0,
            eps_mdot_leak_frac_factor: 1.0,
        })
        .expect_err("bad dt with nonzero mstar_dot must fail closed");
        assert!(err.to_string().contains("dt"), "{bad_dt}: {err}");
    }
}

#[test]
fn total_energy_profile_matches_frozen_and_grav_energy() {
    let spec = CaseSpec {
        tag: "te_prof",
        nz: 32,
        mstar_dot_msun_yr: -1.0e-7,
        dt_yr: 1.0,
        k_below_const_q: 5,
        k_const_mass: 12,
        eps_mdot_factor: 1.0,
        leak_factor: 1.0,
        nonunit_leak: false,
    };
    let (mut m, _frozen, _next, _after, _dt) = build_case(&spec);
    let mut mass_above = 0.0_f64;
    for k in 0..m.nz {
        m.ln_r[k] = m.r[k].ln();
        m.ln_t[k] = m.t[k].ln();
        m.m[k] = m.mstar - mass_above;
        m.m_grav[k] = m.m[k];
        m.cgrav[k] = spyres_const::STANDARD_CGRAV;
        mass_above += m.dm[k];
    }
    let frozen_prof =
        ref_eval_total_energy_profile(&m).expect("frozen profile");
    let got_prof = total_energy_profile(
        &m.dm,
        &m.ln_r,
        &m.energy,
        None,
        (m.m_center, m.r_center),
    )
    .expect("next total_energy_profile");
    let mut worst_rel = 0.0_f64;
    for (k, (&got, &want)) in got_prof.iter().zip(&frozen_prof).enumerate() {
        let r = rel_err(got, want);
        worst_rel = worst_rel.max(r);
        assert!(
            r <= REL_TOL,
            "zone {k}: got={got:.16e} want={want:.16e} rel={r:.3e}"
        );
    }
    let expected_sum: f64 = m
        .dm
        .iter()
        .zip(&m.energy)
        .map(|(dm, e)| dm * e)
        .sum::<f64>()
        + spyres_next_star::physics::grav_energy(&m.dm, &m.ln_r, m.m_center);
    let got_sum: f64 = got_prof.iter().sum();
    let sum_rel = rel_err(got_sum, expected_sum);
    assert!(
        sum_rel <= 1.0e-13,
        "sum mismatch: got={got_sum:.16e} want={expected_sum:.16e} rel={sum_rel:.3e}"
    );
    // Inconsistent length fails closed.
    let err = total_energy_profile(
        &m.dm,
        &m.ln_r[..m.nz - 1],
        &m.energy,
        None,
        (m.m_center, m.r_center),
    )
    .expect_err("length mismatch must fail");
    assert!(err.to_string().contains("inconsistent"), "{err}");
    println!(
        "total_energy_profile worst_rel={worst_rel:.3e} sum_rel={sum_rel:.3e}"
    );
}

#[test]
fn validate_eps_mdot_refuses_thick_layer_and_local_work_by_name() {
    use spyres_next_star::physics::EnergyForm;
    use spyres_next_star::recipe::StarConfig;
    use spyres_next_star::wind_mesh::WindMassRule;

    // ThickLayer + nonzero eps_mdot_factor -> refused naming MesaThreeRegion.
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.energy_form = EnergyForm::TotalEnergy;
    cfg.wind_mass_rule = WindMassRule::ThickLayer;
    cfg.eps_mdot_factor = 1.0;
    let err = cfg
        .validate_eps_mdot()
        .expect_err("ThickLayer + eps_mdot_factor must fail");
    assert!(err.to_string().contains("MesaThreeRegion"), "{err}");

    // LocalWork + MesaThreeRegion + nonzero eps_mdot_factor -> allowed.
    cfg.energy_form = EnergyForm::LocalWork;
    cfg.wind_mass_rule = WindMassRule::MesaThreeRegion;
    cfg.validate_eps_mdot()
        .expect("LocalWork + MesaThreeRegion + eps_mdot_factor must pass");

    // Non-finite eps_mdot_factor -> refused.
    cfg.energy_form = EnergyForm::TotalEnergy;
    cfg.eps_mdot_factor = f64::NAN;
    let err = cfg
        .validate_eps_mdot()
        .expect_err("NaN eps_mdot_factor must fail");
    assert!(err.to_string().contains("finite"), "{err}");

    // Valid combo passes.
    cfg.eps_mdot_factor = 1.0;
    cfg.validate_eps_mdot().expect("valid combo must pass");
}

#[test]
fn eps_mdot_loss_and_gain_match_frozen_on_revised_three_region_mesh() {
    use spyres_next_star::wind_mesh::{
        revise_q_and_dq, update_radius, AdjustMassControls,
    };

    let ctrl = AdjustMassControls::default();
    for (tag, mdot_msun_yr, dt_yr) in
        [("loss_3reg", -5.0e-7, 1.0), ("gain_3reg", 2.0e-7, 1.0)]
    {
        let spec = CaseSpec {
            tag,
            nz: 48,
            mstar_dot_msun_yr: mdot_msun_yr,
            dt_yr,
            k_below_const_q: 1,
            k_const_mass: 2,
            eps_mdot_factor: 1.0,
            leak_factor: 1.0,
            nonunit_leak: false,
        };
        let (mut m, _unused_f, _unused_n, _unused_a, dt) = build_case(&spec);
        let mut mass_above0 = 0.0_f64;
        for k in 0..m.nz {
            m.ln_r[k] = m.r[k].ln();
            m.ln_t[k] = m.t[k].ln();
            m.m[k] = m.mstar - mass_above0;
            m.m_grav[k] = m.m[k];
            m.cgrav[k] = spyres_const::STANDARD_CGRAV;
            mass_above0 += m.dm[k];
        }
        let dm_before = m.dm.clone();
        let ln_r_before = m.ln_r.clone();
        let e_before = m.energy.clone();
        let dom: Vec<usize> = vec![0; m.nz];
        let delta_m = m.mstar_dot * dt;
        let rev = revise_q_and_dq(&dm_before, &m.ln_t, &dom, delta_m, &ctrl)
            .expect("revise_q_and_dq");
        let prof_before_next = total_energy_profile(
            &dm_before,
            &ln_r_before,
            &e_before,
            None,
            (m.m_center, m.r_center),
        )
        .expect("before");
        let prof_before_frozen =
            ref_eval_total_energy_profile(&m).expect("frozen before");

        m.dm.clone_from(&rev.dm_target);
        m.dq.clone_from(&rev.dq);
        m.q.clone_from(&rev.q);
        m.xmstar += delta_m;
        m.mstar = m.xmstar + m.m_center;
        let mut ln_r_after = ln_r_before.clone();
        let ln_rho: Vec<f64> = m.rho.iter().map(|r| r.ln()).collect();
        update_radius(&m.dm, &ln_rho, &mut ln_r_after, m.r_center);
        m.ln_r.clone_from(&ln_r_after);
        for k in 0..m.nz {
            m.r[k] = ln_r_after[k].exp();
        }
        let mut mass_above = 0.0_f64;
        for k in 0..m.nz {
            m.m[k] = m.mstar - mass_above;
            m.m_grav[k] = m.m[k];
            mass_above += m.dm[k];
        }
        let prof_after_next = total_energy_profile(
            &m.dm,
            &m.ln_r,
            &m.energy,
            None,
            (m.m_center, m.r_center),
        )
        .expect("after");

        let frozen_rec = AdjustMassRecord {
            dm_before: dm_before.clone(),
            total_energy_profile_before: prof_before_frozen,
            outer_frac_sub1: rev.frac_sub1[0],
            mid_frac_sub1: rev.frac_sub1[1],
            inner_frac_sub1: rev.frac_sub1[2],
            k_below_const_q: rev.k_below_const_q_1based,
            k_const_mass: rev.k_const_mass_1based,
        };
        let frozen_surf =
            ref_calculate_eps_mdot(&mut m, &frozen_rec, dt).expect("frozen");
        let next_rec = AdjustMassRegions {
            dm_before,
            total_energy_profile_before: prof_before_next,
            outer_frac_sub1: rev.frac_sub1[0],
            mid_frac_sub1: rev.frac_sub1[1],
            inner_frac_sub1: rev.frac_sub1[2],
            k_below_const_q: rev.k_below_const_q_1based,
            k_const_mass: rev.k_const_mass_1based,
        };
        let next_out = eval_eps_mdot(&EpsMdotInputs {
            dm_after: &m.dm,
            peos: &m.peos,
            rho: &m.rho,
            t: &m.t,
            cp: &m.cp,
            grada: &m.grada,
            gradt: &m.gradt,
            lum: &m.lum,
            total_energy_profile_after: &prof_after_next,
            regions: &next_rec,
            mstar_dot: m.mstar_dot,
            dt,
            eps_mdot_factor: 1.0,
            eps_mdot_leak_frac_factor: 1.0,
        })
        .expect("next");

        let (mut worst_rel, mut worst_abs) = (0.0_f64, 0.0_f64);
        for (k, (&got, &want)) in
            next_out.eps_mdot.iter().zip(&m.eps_mdot).enumerate()
        {
            let a = (got - want).abs();
            let r = rel_err(got, want);
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            assert!(
                r <= 1.0e-12 || a <= 1.0e-12,
                "{tag} k={k}: got={got:.16e} want={want:.16e} rel={r:.3e} abs={a:.3e}"
            );
        }
        let ac_rel = rel_err(
            next_out.mdot_acoustic_surface,
            frozen_surf.mdot_acoustic_surface,
        );
        let ad_rel = rel_err(
            next_out.mdot_adiabatic_surface,
            frozen_surf.mdot_adiabatic_surface,
        );
        println!(
            "{tag}: kA={} kB={} worst_rel={worst_rel:.3e} worst_abs={worst_abs:.3e} ac_rel={ac_rel:.3e} ad_rel={ad_rel:.3e}",
            rev.k_below_const_q_1based, rev.k_const_mass_1based
        );
        assert!(ac_rel <= 1.0e-13 && ad_rel <= 1.0e-13);
    }
}

#[test]
fn validate_eps_mdot_checks_leak_frac_factor_domain_by_name() {
    let mut cfg =
        spyres_next_star::recipe::StarConfig::new("basic.net", 0.02, 1.89);
    cfg.eps_mdot_leak_frac_factor = -0.1;
    let err = cfg.validate_eps_mdot().unwrap_err().to_string();
    assert!(err.contains("eps_mdot_leak_frac_factor"), "{err}");

    cfg.eps_mdot_leak_frac_factor = f64::NAN;
    let err = cfg.validate_eps_mdot().unwrap_err().to_string();
    assert!(err.contains("eps_mdot_leak_frac_factor"), "{err}");

    cfg.eps_mdot_leak_frac_factor = 0.0;
    cfg.validate_eps_mdot()
        .expect("eps_mdot_leak_frac_factor = 0.0 is valid");
}
