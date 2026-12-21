// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `init/relax_entropy.rs` (`#[cfg(test)] #[path]`).

use super::*;

#[test]
fn parse_reads_num_pts_then_pairs_ignoring_trailing_values() {
    // The first record's trailing values and the third value of a row
    // are dropped by list-directed reads.
    let text = "3 ignored\n0.0 1.5 9.9\n0.5 2.5\n1.0 3.5\n";
    let (xq, s) = parse_entropy_profile_str(text, "relax_entropy.data").unwrap();
    assert_eq!(xq, vec![0.0, 0.5, 1.0]);
    assert_eq!(s, vec![1.5, 2.5, 3.5]);
}

#[test]
fn parse_accepts_commas_blank_records_and_split_rows() {
    let text = "2\n\n0.25d0, 4.0\n\n0.75\n 8.0\n";
    let (xq, s) = parse_entropy_profile_str(text, "relax_entropy.data").unwrap();
    assert_eq!(xq, vec![0.25, 0.75]);
    assert_eq!(s, vec![4.0, 8.0]);
}

#[test]
fn parse_rejects_truncated_file_and_bad_header_and_bad_number() {
    assert!(parse_entropy_profile_str("", "relax_entropy.data").is_err());
    assert!(parse_entropy_profile_str("two\n0 1\n", "relax_entropy.data").is_err());
    assert!(parse_entropy_profile_str("3\n0 1\n0.5 2\n", "relax_entropy.data").is_err());
    assert!(parse_entropy_profile_str("1\n0 abc\n", "relax_entropy.data").is_err());
}

#[test]
fn target_clamps_outside_knots_and_reproduces_knot_values() {
    let xq = [0.0, 0.5, 1.0];
    let s = [1.0, 2.0, 4.0];
    let t = RelaxEntropyTarget::new(&xq, &s).unwrap();
    let v =
        interp_values(&t.xq, &t.coeffs, &[-1.0, 0.0, 0.5, 1.0, 2.0]).unwrap();
    assert_eq!(v, vec![1.0, 1.0, 2.0, 4.0, 4.0]);
}

#[test]
fn target_rejects_duplicate_knots_matching_mesa_interp_pm() {
    // Upstream `store_rpar` (`star/private/relax.f90:788-807`) passes `xq`
    // directly to `interp_pm`, where `mk_pmquad` (`interp_1d_pm.f90:265-272`)
    // rejects zero interval width `h(i) == 0` (`ierr = -1`) without checking
    // sign reversals across distinct knots.
    assert!(
        RelaxEntropyTarget::new(&[0.0, 0.5, 0.5], &[1.0, 2.0, 3.0]).is_err()
    );
    assert!(RelaxEntropyTarget::new(&[0.0, 1.0, 0.5], &[1.0, 2.0, 3.0]).is_ok());
}

/// A 1 Msun ZAMS model and a target entropy profile equal to
/// `factor * exp(lnS)` at its cell centers (`xq` as in
/// `entropy_relax_other_energy`, `relax.f90:927-930`).
fn zams_and_scaled_target(factor: f64) -> (StarModel, RelaxEntropyTarget) {
    let model = crate::init::zams::load_zams_model(
        crate::controls::StarControls {
            zbase: 0.02,
            ..crate::controls::StarControls::default()
        },
        crate::controls::StarJobControls::default(),
    )
    .expect("1 Msun ZAMS should load");
    let mut xq = vec![model.dq[0] / 2.0];
    for k in 1..model.nz {
        xq.push(xq[k - 1] + (model.dq[k] + model.dq[k - 1]) / 2.0);
    }
    let s: Vec<f64> = model
        .ln_s
        .iter()
        .map(|&ln_s| factor * spyres_math::exp(ln_s))
        .collect();
    let target = RelaxEntropyTarget::new(&xq, &s).expect("target");
    (model, target)
}

/// Mean over the cells of `model` of $|S_k/S^{\mathrm{target}}_k - 1|$,
/// the quantity `relax_entropy_check_model` prints as `avg rel err`
/// (`relax.f90:867, 912-913`). The mesh changes during the relax, so the
/// target is evaluated on the cells of `model` each time.
fn mean_relative_error(model: &StarModel, target: &RelaxEntropyTarget) -> f64 {
    let vals = target.at_cell_centers(model).expect("target at cells");
    (0..model.nz)
        .map(|k| (spyres_math::exp(model.ln_s[k]) / vals[k] - 1.0).abs())
        .sum::<f64>()
        / model.nz as f64
}

#[test]
fn other_energy_is_zero_when_target_equals_current_entropy() {
    let (mut model, target) = zams_and_scaled_target(1.0);
    target.apply_other_energy(&mut model).unwrap();
    // `interp_values` returns each knot value exactly, so
    // `1 - S/S_target = 0` (`relax.f90:940`).
    assert!(model.aux.extra_heat.iter().all(|&h| h == 0.0));
    assert!(model.aux.d_extra_heat_dlnd.iter().all(|&h| h == 0.0));
    assert!(model.aux.d_extra_heat_dlnt.iter().all(|&h| h == 0.0));
}

#[test]
fn other_energy_matches_closed_form_heating_for_scaled_target() {
    // S_target = 1.02 S gives eps = (1 - 1/1.02) E / (tau secyer).
    let (mut model, target) = zams_and_scaled_target(1.02);
    model.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.timescale_for_relax_entropy = 3.0e-7;
    }).unwrap();
    target.apply_other_energy(&mut model).unwrap();
    for k in 0..model.nz {
        let want = (1.0 - 1.0 / 1.02) * spyres_math::exp(model.ln_e[k])
            / (3.0e-7 * SECYER);
        let got = model.aux.extra_heat[k];
        assert!(
            (got - want).abs() <= 1.0e-12 * want.abs(),
            "k={k}: {got} vs {want}"
        );
    }
}

/// `entropy_relax_other_energy` divides the auto-differentiated
/// `s% extra_heat(k)` by `timescale_for_relax_entropy*secyer`
/// (`star/private/relax.f90:943`; `extra_heat` is an
/// `auto_diff_real_star_order1`, `star_data_step_work.inc:286`). That
/// division is `div_self_real`, which forms `q0 = powm1(y)` and sets
/// `val = q0*x%val` and `d1Array = q0*x%d1Array`
/// (`auto_diff/private/auto_diff_real_star_order1_module.f90:1077-1085`),
/// with `powm1_(x) = 1.0_dp / x` (`math/private/math_pown.f90:64-71`).
/// The value is therefore `x * (1/y)`, which differs from `x / y` by one
/// ulp for some inputs; the partials, zero after the real assignment of
/// `relax.f90:942`, stay `q0 * 0 = +0`.
#[test]
fn other_energy_multiplies_by_reciprocal_timescale_bit_for_bit() {
    let (mut model, target) = zams_and_scaled_target(1.02);
    let vals = target.at_cell_centers(&model).expect("target at cells");
    // `( 1d0 - exp(s%lnS(k))/vals(k) ) * exp(s%lnE(k))` (`relax.f90:942`).
    let x: Vec<f64> = (0..model.nz)
        .map(|k| {
            (1.0 - spyres_math::exp(model.ln_s[k]) / vals[k])
                * spyres_math::exp(model.ln_e[k])
        })
        .collect();
    // Pick the first timescale for which `x/y` and `x*(1/y)` differ in
    // at least one cell, so the bit comparison below cannot pass with
    // either formula.
    let timescale = [3.0e-7, 1.0e-9, 0.3, 7.0, 1.0e3]
        .into_iter()
        .find(|&tau| {
            let y = tau * SECYER;
            x.iter()
                .any(|&xk| (xk / y).to_bits() != (xk * (1.0 / y)).to_bits())
        })
        .expect("some timescale should separate x/y from x*(1/y)");
    model.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.timescale_for_relax_entropy = timescale;
    }).unwrap();
    // Stale partials, so the zero check below is not vacuous.
    model.aux.d_extra_heat_dlnd = vec![1.0; model.nz];
    model.aux.d_extra_heat_dlnt = vec![1.0; model.nz];
    target.apply_other_energy(&mut model).unwrap();
    assert_eq!(model.aux.extra_heat.len(), model.nz);
    let q0 = 1.0 / (timescale * SECYER);
    let n_differ = x
        .iter()
        .filter(|&&xk| {
            (xk / (timescale * SECYER)).to_bits() != (xk * q0).to_bits()
        })
        .count();
    assert!(n_differ > 0, "no cell separates x/y from x*(1/y)");
    for k in 0..model.nz {
        assert_eq!(
            model.aux.extra_heat[k].to_bits(),
            (q0 * x[k]).to_bits(),
            "k={k}: extra_heat {} vs q0*x {}",
            model.aux.extra_heat[k],
            q0 * x[k]
        );
        assert_eq!(
            model.aux.d_extra_heat_dlnd[k].to_bits(),
            (q0 * 0.0).to_bits()
        );
        assert_eq!(
            model.aux.d_extra_heat_dlnt[k].to_bits(),
            (q0 * 0.0).to_bits()
        );
    }
}

#[test]
fn relax_entropy_heats_toward_target_and_restores_state() {
    let factor = 1.01;
    let (mut model, target) = zams_and_scaled_target(factor);
    let err0 = mean_relative_error(&model, &target);
    let target_copy = target.clone();
    model.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.timescale_for_relax_entropy = 1.0e-9;
        ctl_mut.max_dt_for_relax_entropy = 1.0e-9;
        ctl_mut.num_timescales_for_relax_entropy = 100.0;
    }).unwrap();
    let before = (
        model.controls.max_model_number,
        model.controls.dxdt_nuc_factor,
        model.controls.mix_factor,
        model.controls.do_element_diffusion,
        model.controls.max_years_for_timestep,
        model.controls.use_other_energy,
        model.dt_next,
        model.time_sec,
        model.model_number,
    );
    do_relax_entropy(
        &mut model,
        3,
        target,
        &mut crate::inlist::runner::DefaultStarExtras,
    )
    .expect("relax entropy");
    let after = (
        model.controls.max_model_number,
        model.controls.dxdt_nuc_factor,
        model.controls.mix_factor,
        model.controls.do_element_diffusion,
        model.controls.max_years_for_timestep,
        model.controls.use_other_energy,
        model.dt_next,
        model.time_sec,
        model.model_number,
    );
    // `do_internal_evolve` restores `model_number`, the rest is restored
    // by `do_relax_entropy` (`relax.f90:788-799`).
    assert_eq!(before, after);
    assert!(model.aux.relax_entropy.is_none());
    let err1 = mean_relative_error(&model, &target_copy);
    assert!(err1 < err0, "entropy moved away: {err0} -> {err1}");
}

#[test]
fn relax_entropy_empty_dq_guard_and_nan_dt_cap_order() {
    let (mut model, target) = zams_and_scaled_target(1.0);
    // `relax.o:0x11a65`: `minsd %xmm2[dt_next], %xmm0[max_dt*secyer]`.
    assert_eq!(
        super::f_min_mesa(
            1.0e-2 * SECYER,
            f64::from_bits(0x7FF8_0000_0000_0000),
        )
        .to_bits(),
        0x7FF8_0000_0000_0000
    );
    assert_eq!(
        super::f_min_mesa(f64::NAN, 5.0).to_bits(),
        5.0_f64.to_bits()
    );

    // Remeshed `nz` resizes and zeroes derivative arrays cleanly.
    let new_nz = model.nz + 1;
    model.aux.d_extra_heat_dlnd = vec![9.0; model.nz - 1];
    model.aux.d_extra_heat_dlnt = vec![9.0; model.nz - 1];
    model.dq.push(0.0);
    model.ln_s.push(model.ln_s[model.nz - 1]);
    model.ln_e.push(model.ln_e[model.nz - 1]);
    model.nz = new_nz;
    target.apply_other_energy(&mut model).expect("resized nz");
    assert_eq!(model.aux.d_extra_heat_dlnd.len(), new_nz);
    assert!(model.aux.d_extra_heat_dlnd.iter().all(|&x| x == 0.0));
    assert_eq!(model.aux.d_extra_heat_dlnt.len(), new_nz);
    assert!(model.aux.d_extra_heat_dlnt.iter().all(|&x| x == 0.0));

    // Empty `nz`/`dq` returns `#1433` error instead of panicking on `dq[0]`.
    model.nz = 0;
    model.dq.clear();
    let err = target.apply_other_energy(&mut model).unwrap_err();
    assert!(err.to_string().contains("#1433"));
}
