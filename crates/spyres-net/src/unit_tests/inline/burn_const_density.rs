// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests for `crate::burn_const_density`.

#[test]
fn test_molar_rhs_follows_upstream_aion_round_trip() {
    // `basic.net` mass numbers that are not powers of two.
    let mut f_differs = false;
    let mut dfdy_differs = false;
    for n in 1..2000_u32 {
        let y = 1.0e-3 * (1.0 + f64::from(n) * 0.000_731);
        for a in [3.0_f64, 12.0, 14.0, 20.0, 24.0] {
            let q = Quad::from_f64(y);
            let expected = (Quad::from_f64(a) * q).to_f64() / a;
            assert_eq!(molar_f(a, q).to_bits(), expected.to_bits());
            f_differs |= expected.to_bits() != y.to_bits();
            let d = molar_dfdy(y, a, 14.0);
            assert_eq!(d.to_bits(), ((y * a / 14.0) * 14.0 / a).to_bits());
            dfdy_differs |= d.to_bits() != y.to_bits();
        }
    }
    // The round trip is not the identity: copying `dydt` and
    // `d_dydt_dy` directly would depart from upstream.
    assert!(f_differs && dfdy_differs);
}

#[test]
fn test_eos_dt_get_with_logs_takes_the_supplied_logs() {
    // `eosDT_get(..., Rho, logRho, T, logT, ...)` is handed `lgRho` and
    // `lgT = y(nvar)/ln10` (`net_burn_const_density.f90:398-401`).
    let g = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    let ht = HelmTable::builtin().expect("builtin HELM table");
    let eos_cfg = EosConfig::default();
    let species = g.num_isos;
    let xa = vec![1.0 / f64::from(u32::try_from(species).unwrap()); species];
    let mut any_log_dependence = false;
    for (lg_rho, lg_t) in [(4.0, 8.5), (2.0, 6.0), (0.5, 5.0), (7.0, 9.0)] {
        let rho = exp10(lg_rho);
        let t = exp10(lg_t);
        let base = eos_dt_get(ht, rho, t, &g.chem_id, &xa, &eos_cfg)
            .expect("eos_dt_get");
        let same = eos_dt_get_with_logs(
            ht,
            rho,
            spyres_math::log10(rho),
            t,
            spyres_math::log10(t),
            &g.chem_id,
            &xa,
            &eos_cfg,
        )
        .expect("with logs");
        for (a, b) in base.res.iter().zip(same.res.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        // The logs only enter through the blend weights, so a small shift
        // is invisible inside a single-EOS region; move far across one.
        for shift in [-3.0, 3.0] {
            let shifted = eos_dt_get_with_logs(
                ht,
                rho,
                lg_rho + shift,
                t,
                lg_t + shift,
                &g.chem_id,
                &xa,
                &eos_cfg,
            );
            let o = shifted.expect(
                "eos_dt_get_with_logs on the shifted logs must succeed",
            );
            any_log_dependence |= base
                .res
                .iter()
                .zip(o.res.iter())
                .any(|(a, b)| a.to_bits() != b.to_bits());
        }
    }
    assert!(
        any_log_dependence,
        "eosDT_get must depend on the supplied logRho/logT"
    );
}

use spyres_eos::{eos_dt_get, I_LN_E};

use super::*;
use crate::{eval_net_with_work, Quad, NUM_RVS};

#[test]
fn test_burn_1_zone_const_density_first_law_energy_and_jacobian_parity() {
    let g = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    let ht = HelmTable::builtin().expect("builtin HELM table");
    let eos_cfg = EosConfig::default();
    let nuclides = NuclideCatalog::builtin_ref();
    let species = g.num_isos;

    let mut x0 = vec![0.0_f64; species];
    let idx_of = |name: &str| {
        g.chem_id
            .iter()
            .position(|&c| {
                nuclides.get_by_id(c).is_some_and(|n| n.name == name)
            })
            .expect("isotope in basic.net")
    };
    let i_he4 = idx_of("he4");
    let i_c12 = idx_of("c12");
    let i_o16 = idx_of("o16");
    x0[i_he4] = 0.85;
    x0[i_c12] = 0.10;
    x0[i_o16] = 0.05;

    let rate_factors = vec![1.0_f64; g.num_reactions];
    let dt = 10.0;
    let lg_rho = 4.0;
    let rho = exp10(lg_rho);
    let lg_t0 = 8.50;
    let input = BurnConstDensityInput {
        t_start: 0.0,
        t_end: dt,
        starting_x: &x0,
        starting_log10_t: lg_t0,
        log10_rho: lg_rho,
        rate_factors: &rate_factors,
        weak_rate_factor: 0.0,
        screening_mode: ScreeningMode::Extended,
        stptry_in: 1.0e-6,
        max_steps: 1000,
        eps: 1.0e-9,
        odescal: 1.0e-10,
    };
    let out = burn_1_zone_const_density(&g, ht, &eos_cfg, &input)
        .expect("burn_1_zone_const_density succeeds");

    let x_sum: f64 = out.ending_x.iter().sum();
    assert!(
        (x_sum - 1.0).abs() < 1.0e-12,
        "baryon sum {x_sum} deviates from 1.0"
    );
    assert!(out.ending_x[i_he4] < x0[i_he4]);
    assert!(out.ending_log10_t > lg_t0);
    assert!(out.avg_eps_nuc > 0.0);

    // Tier 1 First-Law Oracle: int_{T0}^{T1} Cv(rho, T, X_mid) dT == dt * avg_eps_nuc
    let x_mid: Vec<f64> = (0..species)
        .map(|i| 0.5 * (x0[i] + out.ending_x[i]))
        .collect();
    let e0 = spyres_math::exp(
        eos_dt_get(ht, rho, exp10(lg_t0), &g.chem_id, &x_mid, &eos_cfg)
            .unwrap()
            .res[I_LN_E],
    );
    let e1 = spyres_math::exp(
        eos_dt_get(
            ht,
            rho,
            exp10(out.ending_log10_t),
            &g.chem_id,
            &x_mid,
            &eos_cfg,
        )
        .unwrap()
        .res[I_LN_E],
    );
    let de_eos = e1 - e0;
    let de_nuc = dt * out.avg_eps_nuc;
    let rel_err = (de_eos - de_nuc).abs() / de_nuc.abs();
    assert!(
        rel_err <= 2.0e-4,
        "first-law Cv*dT integral mismatch: de_eos={de_eos:.8e}, de_nuc={de_nuc:.8e}, rel={rel_err:.3e}"
    );

    // Tier 1 Central-FD Jacobian verification on the (species + 1) state vector
    let aion: Vec<f64> = g
        .chem_id
        .iter()
        .map(|&c| nuclides.get_by_id(c).unwrap().z_plus_n as f64)
        .collect();
    let nvar = species + 1;
    let mut y_base: Vec<f64> = (0..species).map(|i| x0[i] / aion[i]).collect();
    y_base.push(lg_t0 * LN10);

    let eval_rhs =
        |y: &[f64],
         freeze_comp: Option<(f64, f64, f64, f64, f64, f64, f64)>| {
            let x_cur: Vec<f64> =
                (0..species).map(|i| y[i] * aion[i]).collect();
            let lg_t = y[species] / LN10;
            let temp = exp10(lg_t);
            let comp =
                get_composition_info(nuclides, &g.chem_id, &x_cur, false)
                    .unwrap();
            let eos = eos_dt_get_with_logs(
                ht, rho, lg_rho, temp, lg_t, &g.chem_id, &x_cur, &eos_cfg,
            )
            .unwrap();
            let (abar, zbar, z2bar, ye, cv, eta, d_eta_dlnt) = freeze_comp
                .unwrap_or((
                    comp.abar,
                    comp.zbar,
                    comp.z2bar,
                    comp.ye,
                    eos.res[I_CV],
                    eos.res[I_ETA],
                    eos.d_dln_t[I_ETA],
                ));
            let d_cv_dlnt = eos.d_dln_t[I_CV];
            let mut dydt_buf = vec![[Quad::ZERO; NUM_RVS]; species];
            let mut f = vec![0.0; nvar];
            let mut dfdy = vec![0.0; nvar * nvar];
            with_thread_local_work(&g, |w| {
                let (eps_nuc, d_eps_dt, _, _) = eval_net_with_work(
                    &g,
                    w,
                    &mut dydt_buf,
                    false,
                    &x_cur,
                    temp,
                    lg_t,
                    rho,
                    lg_rho,
                    abar,
                    zbar,
                    z2bar,
                    ye,
                    eta,
                    d_eta_dlnt,
                    0.0,
                    &rate_factors,
                    0.0,
                    ScreeningMode::Extended,
                    false,
                    false,
                )
                .unwrap();
                for j in 0..species {
                    f[j] = dydt_buf[j][0].to_f64();
                }
                f[species] = eps_nuc / (cv * temp);
                match w.outputs() {
                    NetWorkOutputs::Molar {
                        d_eps_nuc_dy,
                        d_dydt_dy,
                        ..
                    } => {
                        for i in 0..species {
                            dfdy[i * nvar..i * nvar + species].copy_from_slice(
                                &d_dydt_dy[i * species..(i + 1) * species],
                            );
                        }
                        for j in 0..species {
                            dfdy[species * nvar + j] =
                                (QCONV * d_eps_nuc_dy[j]) / (cv * temp);
                        }
                    }
                    NetWorkOutputs::DirectCgs { .. } => {
                        unreachable!("basic.net uses molar outputs");
                    }
                }
                dfdy[species * nvar + species] = d_eps_dt.expect("d_eps_dt")
                    / cv
                    - (1.0 + d_cv_dlnt / cv) * eps_nuc / (cv * temp);
            });
            (f, dfdy, (abar, zbar, z2bar, ye, cv, eta, d_eta_dlnt))
        };

    let (f_base, dfdy, frozen) = eval_rhs(&y_base, None);
    // Check (d lnT/dt) / d lnT entry via central FD wrt lnT
    let h_lnt = 1.0e-6;
    let mut y_p = y_base.clone();
    let mut y_m = y_base.clone();
    y_p[species] += h_lnt;
    y_m[species] -= h_lnt;
    let (f_p, _, _) = eval_rhs(&y_p, None);
    let (f_m, _, _) = eval_rhs(&y_m, None);
    let fd_tt = (f_p[species] - f_m[species]) / (2.0 * h_lnt);
    let an_tt = dfdy[species * nvar + species];
    assert!(
        (an_tt - fd_tt).abs() / an_tt.abs().max(fd_tt.abs()) <= 1.0e-5,
        "df_lnT/dlnT mismatch: analytic={an_tt:.8e}, fd={fd_tt:.8e}"
    );

    // Check molar abundance columns (0..species) at frozen macro moments/Cv
    for &j in &[i_he4, i_c12, i_o16] {
        let h_y = 1.0e-6 * y_base[j].max(1.0e-3);
        let mut yp = y_base.clone();
        let mut ym = y_base.clone();
        yp[j] += h_y;
        ym[j] -= h_y;
        let (fp, _, _) = eval_rhs(&yp, Some(frozen));
        let (fm, _, _) = eval_rhs(&ym, Some(frozen));
        for i in 0..=species {
            let fd_ij = (fp[i] - fm[i]) / (2.0 * h_y);
            let an_ij = dfdy[i * nvar + j];
            let scale = an_ij.abs().max(fd_ij.abs());
            let roundoff_floor = 32.0 * f64::EPSILON * f_base[i].abs() / h_y;
            assert!(
                (an_ij - fd_ij).abs() <= roundoff_floor.max(1.0e-18)
                    || (an_ij - fd_ij).abs() <= 1.0e-6 * scale,
                "df[{i}]/dy[{j}] mismatch: analytic={an_ij:.8e}, fd={fd_ij:.8e}"
            );
        }
    }
}

#[test]
fn test_burners_honor_caller_reaction_qs_and_neu_qs() {
    use crate::{
        burn_1_zone, burn_1_zone_const_p, std_reaction_qs_tables,
        Burn1ZoneInput, BurnConstPInput,
    };
    use spyres_num::RosenbrockVariant;

    let g = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    let ht = HelmTable::builtin().expect("builtin HELM table");
    let eos_cfg = EosConfig::default();
    let nuclides = NuclideCatalog::builtin_ref();
    let species = g.num_isos;

    let mut x0 = vec![0.0_f64; species];
    let idx_of = |name: &str| {
        g.chem_id
            .iter()
            .position(|&c| {
                nuclides.get_by_id(c).is_some_and(|n| n.name == name)
            })
            .expect("iso")
    };
    x0[idx_of("he4")] = 0.85;
    x0[idx_of("c12")] = 0.10;
    x0[idx_of("o16")] = 0.05;
    let rf = vec![1.0_f64; g.num_reactions];

    let (mut qs, mut neu_qs) = std_reaction_qs_tables();
    let i_3a = g.reaction_index_by_name("r_he4_he4_he4_to_c12").unwrap() - 1;
    let i_cag = g.reaction_index_by_name("r_c12_ag_o16").unwrap() - 1;
    let cd_input = BurnConstDensityInput {
        t_start: 0.0,
        t_end: 1.0,
        starting_x: &x0,
        starting_log10_t: 8.5,
        log10_rho: 4.0,
        rate_factors: &rf,
        weak_rate_factor: 1.0,
        screening_mode: ScreeningMode::Extended,
        stptry_in: 0.0,
        max_steps: 1000,
        eps: 1.0e-8,
        odescal: 1.0e-10,
    };
    let cd_std = burn_1_zone_const_density_with_qs(
        &g, ht, &eos_cfg, &cd_input, &qs, &neu_qs,
    )
    .expect("cd std");

    let times = [0.0, 1.0];
    let log10_ts = [8.5, 8.5];
    let log10_rhos = [4.0, 4.0];
    let etas = [0.0, 0.0];
    let b1_std = burn_1_zone(
        &g,
        ht,
        &eos_cfg,
        &Burn1ZoneInput {
            t_start: 0.0,
            t_end: 1.0,
            starting_x: &x0,
            times: &times,
            log10_ts: &log10_ts,
            log10_rhos: &log10_rhos,
            etas: &etas,
            dxdt_source_term: None,
            rate_factors: &rf,
            weak_rate_factor: 1.0,
            reaction_qs: &qs,
            reaction_neu_qs: &neu_qs,
            screening_mode: ScreeningMode::Extended,
            stptry_in: 0.0,
            max_steps: 1000,
            eps: 1.0e-8,
            odescal: 1.0e-10,
        },
    )
    .expect("burn_1_zone std");

    let cp_std = burn_1_zone_const_p(
        &g,
        ht,
        &eos_cfg,
        &BurnConstPInput {
            solver: RosenbrockVariant::Rodas4,
            starting_temp: exp10(8.5),
            starting_x: &x0,
            clip: true,
            t_end: 1.0,
            pressure: 1.0e20,
            rate_factors: &rf,
            weak_rate_factor: 1.0,
            reaction_qs: &qs,
            reaction_neu_qs: &neu_qs,
            screening_mode: ScreeningMode::Extended,
            h0: 1.0e-4,
            max_step_size: 1.0,
            max_steps: 1000,
            rtol: 1.0e-8,
            atol: 1.0e-10,
            x_min: -1.0e-10,
        },
    )
    .expect("const_p std");

    // Perturb Q and Qneu strongly on dominant helium-burning pairs
    qs[g.reactions[i_3a].id - 1] *= 5.0;
    qs[g.reactions[i_cag].id - 1] *= 5.0;
    neu_qs[g.reactions[i_cag].id - 1] = 1.5;

    let cd_pert = burn_1_zone_const_density_with_qs(
        &g, ht, &eos_cfg, &cd_input, &qs, &neu_qs,
    )
    .expect("cd pert");
    let b1_pert = burn_1_zone(
        &g,
        ht,
        &eos_cfg,
        &Burn1ZoneInput {
            t_start: 0.0,
            t_end: 1.0,
            starting_x: &x0,
            times: &times,
            log10_ts: &log10_ts,
            log10_rhos: &log10_rhos,
            etas: &etas,
            dxdt_source_term: None,
            rate_factors: &rf,
            weak_rate_factor: 1.0,
            reaction_qs: &qs,
            reaction_neu_qs: &neu_qs,
            screening_mode: ScreeningMode::Extended,
            stptry_in: 0.0,
            max_steps: 1000,
            eps: 1.0e-8,
            odescal: 1.0e-10,
        },
    )
    .expect("burn_1_zone pert");
    let cp_pert = burn_1_zone_const_p(
        &g,
        ht,
        &eos_cfg,
        &BurnConstPInput {
            solver: RosenbrockVariant::Rodas4,
            starting_temp: exp10(8.5),
            starting_x: &x0,
            clip: true,
            t_end: 1.0,
            pressure: 1.0e20,
            rate_factors: &rf,
            weak_rate_factor: 1.0,
            reaction_qs: &qs,
            reaction_neu_qs: &neu_qs,
            screening_mode: ScreeningMode::Extended,
            h0: 1.0e-4,
            max_step_size: 1.0,
            max_steps: 1000,
            rtol: 1.0e-8,
            atol: 1.0e-10,
            x_min: -1.0e-10,
        },
    )
    .expect("const_p pert");

    assert_ne!(
        cd_std.ending_log10_t.to_bits(),
        cd_pert.ending_log10_t.to_bits()
    );
    assert_ne!(b1_std.avg_eps_nuc.to_bits(), b1_pert.avg_eps_nuc.to_bits());
    assert_ne!(
        b1_std.eps_neu_total.to_bits(),
        b1_pert.eps_neu_total.to_bits()
    );
    assert_ne!(cp_std.ending_temp.to_bits(), cp_pert.ending_temp.to_bits());
}

#[test]
fn test_burn_1_zone_ignores_stptry_in_and_dxdt_source_term_per_1230() {
    let g = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    let ht = HelmTable::builtin().expect("builtin HELM table");
    let eos_cfg = EosConfig::default();
    let species = g.num_isos;
    let x0 = vec![1.0 / (species as f64); species];
    let times = [0.0, 1.0];
    let log10_ts = [8.5, 8.5];
    let log10_rhos = [3.0, 3.0];
    let etas = [0.0, 0.0];
    let rf = vec![1.0_f64; g.num_reactions];
    let src = vec![1.0e12_f64; species];

    let base = crate::burn::burn_1_zone(
        &g,
        ht,
        &eos_cfg,
        &crate::burn::Burn1ZoneInput {
            t_start: 0.0,
            t_end: 1.0,
            starting_x: &x0,
            times: &times,
            log10_ts: &log10_ts,
            log10_rhos: &log10_rhos,
            etas: &etas,
            dxdt_source_term: None,
            rate_factors: &rf,
            weak_rate_factor: 1.0,
            reaction_qs: &[],
            reaction_neu_qs: &[],
            screening_mode: ScreeningMode::Extended,
            stptry_in: 0.0,
            max_steps: 1000,
            eps: 1.0e-8,
            odescal: 1.0e-10,
        },
    )
    .expect("baseline burn_1_zone");

    let overridden = crate::burn::burn_1_zone(
        &g,
        ht,
        &eos_cfg,
        &crate::burn::Burn1ZoneInput {
            t_start: 0.0,
            t_end: 1.0,
            starting_x: &x0,
            times: &times,
            log10_ts: &log10_ts,
            log10_rhos: &log10_rhos,
            etas: &etas,
            dxdt_source_term: Some(&src),
            rate_factors: &rf,
            weak_rate_factor: 1.0,
            reaction_qs: &[],
            reaction_neu_qs: &[],
            screening_mode: ScreeningMode::Extended,
            stptry_in: 1.0e-2,
            max_steps: 1000,
            eps: 1.0e-8,
            odescal: 1.0e-10,
        },
    )
    .expect("overridden burn_1_zone");

    for (a, b) in base.ending_x.iter().zip(&overridden.ending_x) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(base.avg_eps_nuc.to_bits(), overridden.avg_eps_nuc.to_bits());
    assert_eq!(base.nstep, overridden.nstep);
    assert_eq!(base.nfcn, overridden.nfcn);
}

#[test]
fn test_netint_with_hook_and_nan_clamp_order() {
    let mut y = [f64::NAN, -0.0];
    let mut x_buf = [0.0_f64; 2];
    crate::burn::unpack_clamped_molar_y(
        0.0,
        &mut [0.5, 0.5],
        &[4.0, 12.0],
        &mut x_buf,
    )
    .expect("finite");
    assert_eq!(x_buf[0], 2.0);
    let err_nan = crate::burn::unpack_clamped_molar_y(
        0.0,
        &mut y,
        &[4.0, 12.0],
        &mut x_buf,
    )
    .unwrap_err();
    assert!(err_nan.to_string().contains("bad y[0]"));

    let mut ode_y = [1.0_f64, 0.5_f64];
    let mut dens_dfdy = [0.0_f64; 4];
    let mut dmat = [0.0_f64; 4];
    let mut work = ();
    let mut seen = Vec::new();
    let (nok, _nbad, nstp) = crate::burn_stepper::netint_with_hook(
        0.0,
        0.05,
        1.0e-12,
        100,
        0.5,
        &mut ode_y,
        1.0e-8,
        2,
        2,
        1.0e-10,
        &mut dens_dfdy,
        &mut dmat,
        &mut work,
        &mut |_x, yv, dydx, _w| {
            dydx[0] = -yv[0];
            dydx[1] = -2.0 * yv[1];
            Ok(())
        },
        &mut |_x, _yv, dfdy, _w| {
            dfdy.copy_from_slice(&[-1.0, 0.0, 0.0, -2.0]);
            Ok(())
        },
        &mut |step, x, yv| {
            seen.push((step, x, yv[0], yv[1]));
            Ok(())
        },
    )
    .expect("netint_with_hook linear decay");
    assert!(nok >= 1 && nstp >= 1);
    assert!(seen.len() >= 2 && seen.first().unwrap().0 == 1);
    assert_eq!(seen.last().unwrap().0, nstp);
    assert!((ode_y[0] - spyres_math::exp(-0.5)).abs() < 1.0e-7);
    assert!((ode_y[1] - 0.5 * spyres_math::exp(-1.0)).abs() < 1.0e-7);
}

#[test]
fn test_burn_1_zone_const_p_ros2_rose2_rodas3_converge_distinctly() {
    use spyres_num::RosenbrockVariant;

    let g = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    let ht = HelmTable::builtin().expect("builtin HELM table");
    let eos_cfg = EosConfig::default();
    let nuclides = NuclideCatalog::builtin_ref();
    let mut x0 = vec![0.0_f64; g.num_isos];
    for (name, val) in [("he4", 0.7_f64), ("c12", 0.2_f64), ("o16", 0.1_f64)] {
        let slot = g.net_iso[nuclides.get_nuclide_index(name).unwrap()];
        x0[slot - 1] = val;
    }
    let rf = vec![1.0_f64; g.num_reactions];

    let run = |solver| {
        crate::burn_const_p::burn_1_zone_const_p(
            &g,
            ht,
            &eos_cfg,
            &crate::burn_const_p::BurnConstPInput {
                solver,
                starting_temp: 1.5e9,
                starting_x: &x0,
                clip: false,
                t_end: 1.0e-2,
                pressure: 1.0e23,
                rate_factors: &rf,
                weak_rate_factor: 1.0,
                reaction_qs: &[],
                reaction_neu_qs: &[],
                screening_mode: ScreeningMode::Extended,
                h0: 1.0e-6,
                max_step_size: 1.0,
                max_steps: 5000,
                rtol: 1.0e-6,
                atol: 1.0e-8,
                x_min: -1.0e-10,
            },
        )
        .unwrap_or_else(|e| panic!("{solver:?} failed: {e}"))
    };

    let ros2 = run(RosenbrockVariant::Ros2);
    let rose2 = run(RosenbrockVariant::Rose2);
    let rodas3 = run(RosenbrockVariant::Rodas3);
    let rodas4 = run(RosenbrockVariant::Rodas4);

    for (name, out) in [
        ("Ros2", &ros2),
        ("Rose2", &rose2),
        ("Rodas3", &rodas3),
        ("Rodas4", &rodas4),
    ] {
        let sum_x: f64 = out.ending_x.iter().sum();
        assert!((sum_x - 1.0).abs() < 1.0e-7, "{name} mass sum={sum_x}");
        assert!(out.ending_temp.is_finite() && out.ending_temp > 1.0e9);
    }
    assert_ne!(
        (ros2.nfcn, ros2.nstep, ros2.ending_temp.to_bits()),
        (rodas4.nfcn, rodas4.nstep, rodas4.ending_temp.to_bits())
    );
    assert_ne!(
        (rose2.nfcn, rose2.nstep, rose2.ending_temp.to_bits()),
        (rodas4.nfcn, rodas4.nstep, rodas4.ending_temp.to_bits())
    );
    assert_ne!(
        (rodas3.nfcn, rodas3.nstep, rodas3.ending_temp.to_bits()),
        (rodas4.nfcn, rodas4.nstep, rodas4.ending_temp.to_bits())
    );
}
