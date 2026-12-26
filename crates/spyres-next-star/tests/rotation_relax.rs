// SPDX-License-Identifier: GPL-3.0-or-later
//! Turning rotation on and relaxing it to a uniform rate (`#2225`,
//! rotation slice S2 step 6a): `set_uniform_omega` and the relaxation's
//! surface averages against the frozen engine bit for bit, and the
//! per-model target and end of `relax_omega_check_model` in closed form.

use spyres_next_engine::state::State;
use spyres_next_num::{Arithmetic, Exact, MathPolicy};
use spyres_next_star::rotation::{w_of_omega, RotationControls};
use spyres_next_star::rotation_relax::{
    relax_surface_averages_on, set_rotation_flag, uniform_j_rot_on, RelaxFaces,
    RelaxOmega, RelaxOmegaKind,
};
use spyres_next_star::rotation_surface::SurfAvgWindow;
use spyres_star::io::report::set_surf_avg_rotation_info;
use spyres_star::{
    apply_uniform_rotation, load_zams_model, set_hydro_vars, set_i_rot,
    StarControls, StarJobControls, StarModel,
};

/// MESA's own elementary functions (`math_lib` on `CRMATH`: `exp`
/// rounded down, `log` and `log10` toward zero, `pow` through the frozen
/// engine's strict `pow`), so the kernels can be run in MESA's arithmetic
/// against the frozen engine. This engine's [`Exact`] rounds them to
/// nearest instead, which moves a few faces by an ulp.
#[derive(Debug, Clone, Copy, Default)]
struct MesaMath;

impl MathPolicy for MesaMath {
    const ARITHMETIC: Arithmetic = Arithmetic::Exact;
    fn exp(x: f64) -> f64 {
        spyres_math::exp(x)
    }
    fn ln(x: f64) -> f64 {
        spyres_math::log(x)
    }
    fn log10(x: f64) -> f64 {
        spyres_math::log10(x)
    }
    fn pow(x: f64, y: f64) -> f64 {
        spyres_math::pow(x, y)
    }
    fn mul_add(a: f64, b: f64, c: f64) -> f64 {
        a * b + c
    }
}

/// The frozen engine's 1 Msun ZAMS model with rotation on and `omega` 0.
fn frozen_zams() -> StarModel {
    let mut controls = StarControls {
        rotation_flag: true,
        ..StarControls::default()
    };
    controls.initial_mass = 1.0;
    controls.initial_z = 0.02;
    controls.zbase = 0.02;
    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("1 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model
}

/// This crate's state of the frozen model's cells and faces.
fn state_of(model: &StarModel) -> State {
    let nz = model.nz;
    State {
        dm: model.dm[..nz].to_vec(),
        ln_rho: model.lnd[..nz].to_vec(),
        ln_t: model.ln_t[..nz].to_vec(),
        ln_r: model.ln_r[..nz].to_vec(),
        lum: model.lum[..nz].to_vec(),
        j_rot: Some(model.j_rot[..nz].to_vec()),
        inner: spyres_next_engine::state::InnerBoundary {
            m: model.m_center,
            r: model.r_center,
            l: model.l_center,
        },
        ..State::default()
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `set_uniform_omega`: the frozen engine's `apply_uniform_rotation` and
/// [`uniform_j_rot_on`] in MESA's arithmetic ([`MesaMath`]) on the frozen
/// model's face radii (`exp` of its `ln R`) and masses give the same
/// `j_rot` on every face to the bit, at a
/// slow rate and at one fast enough that the outer faces reach
/// `w_div_wcrit_max` (the clipped branch).
///
/// Under this engine's [`Exact`] the result is within 7 ulp of MESA's on
/// every face. Derivation: `w` is a bisection midpoint (a dyadic grid
/// point) or the clip `w_max`, the same under both policies wherever the
/// bisection takes the same branches, which the test checks face by face.
/// With `w` equal, the one policy-dependent call is `ln(1 - w^4)`; two
/// correctly rounded results differ by at most one ulp, `u = 2^-53` for
/// `|ln| < 1` (`w <= 0.89`). That `ln` enters `b` and `a` with weights
/// `0.837` and `0.558`, so `i_rot` moves by at most `(0.837 / b + 0.558 /
/// a) u = 0.93 u` relative (`b >= 1.0`, `a >= 1.0`; at `w = 0.89`, `b = 1.60`,
/// `a = 1.37`). The perturbed operands can then round differently in `b`
/// and `a` (at most `0.63 u` and `0.73 u` relative, half an ulp of values
/// in `[1, 2)`), `1 / a`, the two products and the factor `omega` (`u`
/// each): `6.3 u` relative in all, at most 7 ulp of the result.
#[test]
fn uniform_rotation_is_the_frozen_engines_bit_for_bit() {
    let c = RotationControls::default();
    for omega in [1e-4, 2e-3] {
        let mut model = frozen_zams();
        let nz = model.nz;
        let r: Vec<f64> = model.ln_r[..nz]
            .iter()
            .map(|&v| spyres_math::exp(v))
            .collect();
        let m = model.m[..nz].to_vec();
        apply_uniform_rotation(&mut model, omega);
        let ours =
            uniform_j_rot_on::<MesaMath>(&r, &m, omega, model.cgrav[0], &c);
        assert_eq!(bits(&ours), bits(&model.j_rot[..nz]), "omega {omega:e}");
        // This engine's arithmetic: within the 7 ulp derived above, where
        // the bisection lands on the same `w`.
        for k in 0..nz {
            let g = model.cgrav[0];
            let w_mesa = w_of_omega::<MesaMath>(r[k], m[k], omega, g, &c);
            let w_exact = w_of_omega::<Exact>(r[k], m[k], omega, g, &c);
            assert_eq!(w_mesa.to_bits(), w_exact.to_bits(), "w, face {k}");
        }
        let exact =
            uniform_j_rot_on::<Exact>(&r, &m, omega, model.cgrav[0], &c);
        let ulp = exact
            .iter()
            .zip(&ours)
            .map(|(a, b)| a.to_bits().abs_diff(b.to_bits()))
            .max()
            .unwrap_or(0);
        assert!(ulp <= 7, "omega {omega:e}: {ulp} ulp under Exact");
        eprintln!("omega {omega:e}: at most {ulp} ulp under Exact");
        let clipped =
            model.aux.w_div_wc[..nz].iter().filter(|&&w| w >= c.w_max);
        assert_eq!(clipped.count() > 0, omega > 1e-3, "omega {omega:e}");
    }
}

/// The relaxation's surface averages (`set_i_rot(s, .false.)`, then
/// `set_surf_avg_rotation_info`, `relax.f90:1338-1340`): the frozen engine
/// on a uniformly rotating model and [`relax_surface_averages_on`] in
/// MESA's arithmetic ([`MesaMath`]) on the same cells and faces (the
/// model's radii, masses, temperatures and opacities) agree to the bit in
/// `omega` of every face and in ten averages; MESA's opacity average is
/// twice ours (`#181`) within `3 n u` relative, `n` the cells in the
/// window (the derivation is at `assert_opacity_is_half_of_mesas` in
/// `tests/rotation_surface.rs`), taken here at its ceiling `n = nz`.
#[test]
fn the_relaxations_surface_averages_are_the_frozen_engines_bit_for_bit() {
    let c = RotationControls::default();
    let mut model = frozen_zams();
    apply_uniform_rotation(&mut model, 2e-4);
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    let s = state_of(&model);
    set_i_rot(&mut model, false);
    set_surf_avg_rotation_info(&mut model);
    let f = model.aux.surf_avg_rot;
    let nz = model.nz;
    let faces = RelaxFaces {
        r: &model.r[..nz],
        m: &model.m[..nz],
        t: &model.t[..nz],
    };
    let (ours, info) = relax_surface_averages_on::<MesaMath>(
        &s,
        faces,
        &model.opacity[..nz],
        model.controls.tau_factor * model.tau_base,
        model.cgrav[0],
        &c,
        SurfAvgWindow {
            tau_min: model.controls.output.surf_avg_tau_min,
            tau_max: model.controls.output.surf_avg_tau,
        },
    )
    .expect("ours");
    assert_eq!(bits(&info.omega), bits(&model.omega[..nz]), "omega");
    let want = [
        f.omega,
        f.omega_crit,
        f.w_div_w_crit,
        f.j_rot,
        f.v_rot_cm_s,
        f.v_crit_cm_s,
        f.v_div_v_crit,
        f.lrad_div_ledd,
        f.log_t,
        f.log_rho,
    ];
    let got = [
        ours.omega,
        ours.omega_crit,
        ours.w_div_w_crit,
        ours.j_rot,
        ours.v_rot,
        ours.v_crit,
        ours.v_div_v_crit,
        ours.lrad_div_ledd,
        ours.log_t,
        ours.log_rho,
    ];
    assert_eq!(bits(&got), bits(&want), "{got:?} vs {want:?}");
    #[allow(clippy::cast_precision_loss)]
    let bound = 3.0 * nz as f64 * f64::EPSILON / 2.0;
    let rel = ((2.0 * ours.opacity - f.opacity) / f.opacity).abs();
    assert!(rel <= bound, "opacity: {rel:e} > {bound:e}");
    assert!(ours.omega_crit > ours.omega && ours.omega > 0.0);
}

/// `relax_omega_check_model` (`relax.f90:1328-1370`) in closed form: the
/// rate blends linearly from the start over `num_steps` models, the target
/// is `target * omega_crit_avg_surf`, and the relaxation ends within
/// `1e-4` of it or 50 models past the blend.
#[test]
fn the_relaxation_blends_over_its_steps_and_ends_at_the_target_or_the_overrun()
{
    let relax = RelaxOmega {
        kind: RelaxOmegaKind::OmegaDivOmegaCrit,
        target: 0.75,
        num_steps: 50,
        start_model: 10,
        start_omega: 0.0,
    };
    let crit = 4e-4;
    let want = 0.75 * crit;
    let first = relax.check(10, 0.0, crit);
    assert_eq!(
        (first.new_omega, first.this_step_omega, first.last),
        (want, 0.0, false)
    );
    let mid = relax.check(35, 1e-4, crit);
    assert_eq!(mid.this_step_omega, 0.5 * want);
    assert!(!mid.last);
    // Past the blend the rate is the target; the end needs the surface
    // within 1e-4 of it.
    let past = relax.check(70, want * (1.0 - 2e-4), crit);
    assert_eq!((past.this_step_omega, past.last), (want, false));
    assert!(relax.check(70, want * (1.0 - 5e-5), crit).last);
    assert!(relax.check(111, 0.0, crit).last, "overrun");
    assert!(!relax.check(110, 0.0, crit).last);
    let rate = RelaxOmega {
        kind: RelaxOmegaKind::Omega,
        ..relax
    };
    assert_eq!(rate.check(60, 0.0, crit).new_omega, 0.75);
}

/// `set_rotation_flag`: a state without rotation gets `j_rot` zero on every
/// face, and one with rotation is left as it is.
#[test]
fn turning_rotation_on_starts_from_zero_angular_momentum() {
    let mut s = State {
        dm: vec![1.0; 4],
        ln_r: vec![0.0; 4],
        ..State::default()
    };
    set_rotation_flag(&mut s);
    assert_eq!(s.j_rot.as_deref(), Some(&[0.0; 4][..]));
    s.j_rot = Some(vec![1.0; 4]);
    set_rotation_flag(&mut s);
    assert_eq!(s.j_rot.as_deref(), Some(&[1.0; 4][..]));
}
