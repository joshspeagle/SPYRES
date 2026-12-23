// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `hydro/vars.rs` (`#[cfg(test)] #[path]`).

use super::*;
use crate::controls::{StarControls, StarJobControls};

fn cid(name: &str) -> usize {
    spyres_chem::NuclideCatalog::builtin_ref()
        .get_by_name(name)
        .expect("isotope in the catalog")
        .chem_id
}

fn model(names: &[&str], xa: &[f64]) -> StarModel {
    let mut m = StarModel::new(
        2,
        names.iter().map(|n| cid(n)).collect(),
        StarJobControls::default(),
        StarControls::default(),
    );
    m.xa = xa.to_vec();
    m
}

/// `turb_support.f90:174`: `XH1 = xa(h1,k)`, not `X = h1 + h2` (#556).
#[test]
fn thermohaline_xh1_is_the_h1_mass_fraction_not_summed_hydrogen() {
    // Zone 1 (0-based) has h1 = 0.25, h2 = 0.125, he4 = 0.625.
    let m = model(&["h1", "h2", "he4"], &[0.5, 0.25, 0.25, 0.25, 0.125, 0.625]);
    let x = thermohaline_xh1(&m, 1, ThermohalineOption::BrownGaraudStellmach13)
        .unwrap();
    assert_eq!(x.to_bits(), 0.25_f64.to_bits());
}

/// #557: no `h1` in the network is an explicit error for the options
/// that read `XH1`, and an unread `NaN` for `Kippenhahn`.
/// A case `other_cgrav` hook that scales `cgrav` by a constant.
struct HalfCgrav;

impl crate::state::aux_hooks::StarModelHook for HalfCgrav {
    fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
        let nz = model.nz;
        model.cgrav[..nz].fill(0.5 * spyres_const::STANDARD_CGRAV);
        Ok(())
    }
}

/// `default_other_cgrav` sets `cgrav(:) = standard_cgrav`
/// (`star/other/other_cgrav.f90:42`); an installed hook replaces it.
#[test]
fn set_cgrav_without_hook_runs_default_and_with_hook_runs_the_hook() {
    let mut m = model(&["h1", "he4"], &[0.7, 0.3, 0.7, 0.3]);
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_cgrav = true;
    }).unwrap();
    m.cgrav.fill(-1.0);
    set_cgrav(&mut m).expect("default other_cgrav");
    assert_eq!(m.cgrav.len(), m.nz);
    for (k, g) in m.cgrav.iter().enumerate() {
        assert_eq!(
            g.to_bits(),
            spyres_const::STANDARD_CGRAV.to_bits(),
            "k={k}"
        );
    }
    m.aux.other_cgrav =
        Some(crate::state::aux_hooks::StarModelHookHandle::new(HalfCgrav));
    set_cgrav(&mut m).expect("hooked other_cgrav");
    for (k, g) in m.cgrav.iter().enumerate() {
        assert_eq!(
            g.to_bits(),
            (0.5 * spyres_const::STANDARD_CGRAV).to_bits(),
            "k={k}"
        );
    }
}

#[test]
fn thermohaline_xh1_without_h1_errors_only_for_options_that_read_it() {
    let m = model(&["he4", "c12"], &[0.5, 0.5, 0.5, 0.5]);
    for opt in [
        ThermohalineOption::BrownGaraudStellmach13,
        ThermohalineOption::TraxlerGaraudStellmach11,
    ] {
        let err = thermohaline_xh1(&m, 0, opt).unwrap_err();
        assert!(format!("{err}").contains("#557"), "{err}");
    }
    assert!(thermohaline_xh1(&m, 0, ThermohalineOption::Kippenhahn)
        .unwrap()
        .is_nan());
}

/// `turb_support.f90:174-180`: `other_mlt_results` receives `XH1` whatever
/// the thermohaline option, so without `h1` it is an error (#557, #1606).
#[test]
fn other_mlt_results_xh1_without_h1_errors_for_every_option() {
    let m = model(&["he4", "c12"], &[0.5, 0.5, 0.5, 0.5]);
    let err = other_mlt_results_xh1(&m, 1).unwrap_err();
    assert!(format!("{err}").contains("#557"), "{err}");
    let m = model(&["h1", "he4"], &[0.7, 0.3, 0.6, 0.4]);
    assert_eq!(
        other_mlt_results_xh1(&m, 1).unwrap().to_bits(),
        0.6_f64.to_bits()
    );
}

/// `turb_info.f90:291-332`: `set_no_mixing` never writes `s% sig(k)`, so
/// crystallized and phase-separation faces keep their `sig` (#161).
#[test]
fn set_no_mixing_face_leaves_sig_unchanged_for_solid_and_mixed_faces() {
    for mix_type in
        [MixingType::Crystallized, MixingType::PhaseSeparationMixing]
    {
        let mut m = model(&["h1", "he4"], &[0.5, 0.5, 0.5, 0.5]);
        m.sig = vec![3.5e-7; m.nz];
        let ad = StarAdOrder1::ZERO;
        set_no_mixing_face(&mut m, 1, ad, ad, ad, 1.0, mix_type);
        assert_eq!(m.sig[1].to_bits(), 3.5e-7_f64.to_bits(), "{mix_type:?}");
        assert_eq!(m.mlt_d[1], 0.0);
        assert_eq!(m.aux.mixing.mlt_mixing_type[1], mix_type);
    }
}

/// `turb_info.f90:291-332, 389-399`: neither `set_no_mixing` nor
/// `switch_to_radiative` writes `gradT_sub_grada`; `set_no_mixing` does not
/// write `mlt_gradT` either.
#[test]
fn no_mixing_paths_leave_gradt_sub_grada_and_mlt_gradt_unchanged() {
    let mut m = model(&["h1", "he4"], &[0.5, 0.5, 0.5, 0.5]);
    m.aux.mixing.gradt_sub_grada = vec![0.125; m.nz];
    m.aux.mixing.mlt_gradt = vec![0.25; m.nz];
    let mut gr = StarAdOrder1::ZERO;
    gr.val = 0.4;
    let mut ga = StarAdOrder1::ZERO;
    ga.val = 0.3;
    set_no_mixing_face(
        &mut m,
        1,
        ga,
        gr,
        StarAdOrder1::ZERO,
        1.0,
        MixingType::NoMixing,
    );
    assert_eq!(m.aux.mixing.gradt_sub_grada[1], 0.125);
    assert_eq!(m.aux.mixing.mlt_gradt[1], 0.25);
    assert_eq!(m.gradt[1], 0.4);
    m.gradr_ad[0] = gr;
    switch_to_radiative(&mut m, 0);
    assert_eq!(m.aux.mixing.gradt_sub_grada[0], 0.125);
    assert_eq!(m.gradt[0], 0.4);
}

/// A 1 Msun ZAMS model with an empty microphysics cache and zeroed cache
/// counters, and the zone index whose `xa` the xa-fix tests perturb.
fn zams_with_cold_cache() -> (StarModel, usize) {
    let ctrl = StarControls {
        initial_mass: 1.0,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut m = crate::load_zams_model(ctrl, StarJobControls::default())
        .expect("1 Msun ZAMS");
    m.aux.micro_cache.clear();
    m.micro_cache_hits = 0;
    m.micro_cache_misses = 0;
    let k = m.nz / 2;
    (m, k)
}

/// Gives zone `k` an `xa` that `set_basic_vars` would change: the least
/// abundant species becomes `-1e-20` and `h1` gains `1e-9`, so the cell
/// has a negative entry and `|sum(xa) - 1| > 1e-12`. Returns the bits of
/// the perturbed cell.
fn perturb_cell_xa(m: &mut StarModel, k: usize) -> Vec<u64> {
    let species = m.species;
    let h1 = m.chem_id.iter().position(|&c| c == cid("h1")).unwrap();
    let cell = &mut m.xa[k * species..(k + 1) * species];
    let j_min = (0..species)
        .filter(|&j| j != h1)
        .min_by(|&a, &b| cell[a].total_cmp(&cell[b]))
        .unwrap();
    cell[j_min] = -1.0e-20;
    cell[h1] += 1.0e-9;
    let sum: f64 = cell.iter().sum();
    assert!((sum - 1.0).abs() > 1.0e-12, "sum {sum}");
    cell.iter().map(|x| x.to_bits()).collect()
}

/// The clamp and renormalization of one cell written out from
/// `star/private/hydro_vars.f90:746-754`: `max(0d0, min(1d0, x))`, the
/// sequential sum, and the division when `abs(sum_xa - 1d0) > 1d-12`.
fn upstream_fixed_xa(cell_bits: &[u64]) -> Vec<f64> {
    // `min`/`max` as the Fortran intrinsics, not `clamp`.
    #[allow(clippy::manual_clamp)]
    let mut x: Vec<f64> = cell_bits
        .iter()
        .map(|&b| f64::from_bits(b).min(1.0).max(0.0))
        .collect();
    let mut sum_xa = 0.0;
    for &v in &x {
        sum_xa += v;
    }
    if (sum_xa - 1.0).abs() > 1.0e-12 {
        for v in &mut x {
            *v /= sum_xa;
        }
    }
    x
}

/// Asserts that zone `k` holds `xa == want` and that its `abar`, `zbar`,
/// `z2bar` and `ye` are `get_composition_info` of that `xa`, all to the
/// bit.
fn assert_cell_xa_and_moments(
    m: &StarModel,
    k: usize,
    want: &[f64],
    label: &str,
) {
    let species = m.species;
    let cell = &m.xa[k * species..(k + 1) * species];
    for (j, (&got, &w)) in cell.iter().zip(want).enumerate() {
        assert_eq!(got.to_bits(), w.to_bits(), "{label}: xa[{j}]");
    }
    let comp = spyres_chem::get_composition_info(
        spyres_chem::NuclideCatalog::builtin_ref(),
        &m.chem_id,
        want,
        true,
    )
    .unwrap();
    assert_eq!(m.abar[k].to_bits(), comp.abar.to_bits(), "{label}: abar");
    assert_eq!(m.zbar[k].to_bits(), comp.zbar.to_bits(), "{label}: zbar");
    assert_eq!(m.z2bar[k].to_bits(), comp.z2bar.to_bits(), "{label}: z2bar");
    assert_eq!(m.ye[k].to_bits(), comp.ye.to_bits(), "{label}: ye");
}

/// The solver's evaluation, as `eval_henyey_equations_into` makes it:
/// `set_hydro_vars` while `doing_struct_burn_mix`.
fn solver_set_hydro_vars(m: &mut StarModel) {
    m.aux.doing_struct_burn_mix = true;
    let res = set_hydro_vars(m, false, false);
    m.aux.doing_struct_burn_mix = false;
    res.expect("solver set_hydro_vars");
}

/// `set_vars_for_solver` passes `skip_basic_vars = .true.`
/// (`star/private/solver_support.f90:824`), so the clamp and
/// renormalization of `xa` in `set_basic_vars`
/// (`star/private/hydro_vars.f90:746-754`) does not run inside the
/// solver, while `do_eos_for_cell` still takes the composition moments
/// from the `xa` as it stands (`star/private/micro.f90:321-324`).
#[test]
fn solver_evaluation_leaves_unnormalized_negative_xa_unchanged_and_uses_it_for_moments(
) {
    let (mut m, k) = zams_with_cold_cache();
    let bits = perturb_cell_xa(&mut m, k);
    solver_set_hydro_vars(&mut m);
    let want: Vec<f64> = bits.iter().map(|&b| f64::from_bits(b)).collect();
    assert_cell_xa_and_moments(&m, k, &want, "solver");
}

/// `set_vars` runs `set_basic_vars` (`star/private/hydro_vars.f90:60-85`),
/// which clamps each `xa` to `[0, 1]` and renormalizes the cell when its
/// sum is off by more than `1e-12` (`hydro_vars.f90:746-754`).
#[test]
fn set_vars_clamps_and_renormalizes_unnormalized_negative_xa() {
    let (mut m, k) = zams_with_cold_cache();
    let bits = perturb_cell_xa(&mut m, k);
    set_vars(&mut m).expect("set_vars");
    let want = upstream_fixed_xa(&bits);
    assert!(want.iter().zip(&bits).any(|(w, &b)| w.to_bits() != b));
    assert_cell_xa_and_moments(&m, k, &want, "set_vars");
}

/// A cache entry from a solver evaluation holds an `xa` that
/// `set_basic_vars` did not fix (`star/private/solver_support.f90:824`),
/// so it serves a repeat solver evaluation but not `set_vars` at the same
/// state, which must evaluate and run the fix
/// (`star/private/hydro_vars.f90:746-754`).
#[test]
fn solver_cache_entry_hits_for_solver_and_misses_for_set_vars_which_fixes_xa() {
    let (mut m, k) = zams_with_cold_cache();
    let bits = perturb_cell_xa(&mut m, k);
    let raw: Vec<f64> = bits.iter().map(|&b| f64::from_bits(b)).collect();

    solver_set_hydro_vars(&mut m);
    assert_eq!((m.micro_cache_hits, m.micro_cache_misses), (0, 1));
    assert_cell_xa_and_moments(&m, k, &raw, "solver, cold");

    solver_set_hydro_vars(&mut m);
    assert_eq!((m.micro_cache_hits, m.micro_cache_misses), (1, 1));
    assert_cell_xa_and_moments(&m, k, &raw, "solver, cached");

    set_vars(&mut m).expect("set_vars");
    assert_eq!((m.micro_cache_hits, m.micro_cache_misses), (1, 2));
    let fixed = upstream_fixed_xa(&bits);
    assert_cell_xa_and_moments(&m, k, &fixed, "set_vars");
}

/// Simulates `adjust_mesh_split_merge::revise_star_radius` followed by
/// `pack_xh` and `need_to_setvars = true`: `set_vars_for_new_step` must
/// unpack `r = exp(ln_r)` (`hydro_vars.f90:226, 311`) and update `rmid`
/// (`hydro_vars.f90:758`).
#[test]
#[allow(clippy::manual_midpoint)]
fn set_vars_for_new_step_unpacks_r_and_sets_rmid_after_revise_radius() {
    let (mut m, _) = zams_with_cold_cache();
    let nz = m.nz;
    let frac = 1.0 + 1.0e-5;
    for k in 0..nz {
        m.r[k] *= frac;
        m.ln_r[k] = spyres_math::log(m.r[k]);
    }
    m.pack_xh();
    m.aux.need_to_setvars = true;
    crate::evolve::support::set_vars_for_new_step(&mut m)
        .expect("set_vars_for_new_step");

    for k in 0..nz {
        let want_r = spyres_math::exp(m.ln_r[k]);
        assert_eq!(m.r[k].to_bits(), want_r.to_bits());
        let r_in = if k + 1 < nz { m.r[k + 1] } else { m.r_center };
        let want_rmid = spyres_math::pow(
            0.5 * (spyres_math::pow3(m.r[k]) + spyres_math::pow3(r_in)),
            1.0 / 3.0,
        );
        assert_eq!(m.rmid[k].to_bits(), want_rmid.to_bits());
    }
}

#[test]
fn set_vars_errors_on_short_xh_instead_of_skipping() {
    let (mut m, _) = zams_with_cold_cache();
    m.xh.pop();
    let err = set_vars(&mut m).expect_err("short xh must fail set_vars");
    assert!(matches!(err, StarError::InvalidInput(_)), "{err}");
}

#[test]
fn set_basic_vars_preserves_r_and_set_rmid_skips_when_micro_skipped() {
    let (mut m, _) = zams_with_cold_cache();
    let sentinel_r0 = m.r[0] * (1.0 + 1.0e-7);
    m.r[0] = sentinel_r0;
    m.aux.rmid_start[0] = -1.0e99;

    crate::micro::micro::set_basic_vars(&mut m).expect("set_basic_vars");
    assert_eq!(
        m.r[0].to_bits(),
        sentinel_r0.to_bits(),
        "set_basic_vars must not overwrite r = exp(ln_r)"
    );
    let want_rmid0 = spyres_math::pow(
        0.5 * (spyres_math::pow3(sentinel_r0) + spyres_math::pow3(m.r[1])),
        1.0 / 3.0,
    );
    assert_eq!(m.rmid[0].to_bits(), want_rmid0.to_bits());
    assert_eq!(m.aux.rmid_start[0].to_bits(), want_rmid0.to_bits());

    // Warm the cache cleanly, then force a cache hit with `set_vars`
    // (`skips.micro = false`, `fix_xa = true`): `rmid` must still update.
    m.unpack_xh();
    set_vars(&mut m).expect("warm cache");
    m.r[0] = sentinel_r0;
    m.aux.rmid_start[0] = -1.0e99;
    set_hydro_vars_with_skips(
        &mut m,
        false,
        false,
        SetHydroVarsSkips {
            reset_starting_vectors: false,
            ..SetHydroVarsSkips::default()
        },
    )
    .expect("cache hit must still run set_rmid");
    assert_eq!(m.micro_cache_hits, 1);
    assert_eq!(m.rmid[0].to_bits(), want_rmid0.to_bits());
    assert_eq!(m.aux.rmid_start[0].to_bits(), want_rmid0.to_bits());

    // `set_final_vars` (`skips.micro = true`) must leave `rmid` alone.
    let rmid0_before_skip = m.rmid[0];
    m.r[0] = sentinel_r0 * 1.01;
    set_hydro_vars_with_skips(
        &mut m,
        true,
        true,
        SetHydroVarsSkips {
            micro: true,
            mlt: true,
            solver: false,
            reset_starting_vectors: false,
            ..SetHydroVarsSkips::default()
        },
    )
    .expect("skips.micro = true");
    assert_eq!(m.rmid[0].to_bits(), rmid0_before_skip.to_bits());
}

#[test]
fn set_scale_height_matches_upstream_formula_and_skips_mlt_path() {
    // Hand-derivable cases from `star/private/star_utils.f90:1716-1747`:
    // 1. Surface face (k=0) uses rho[0], peos[0] directly (`alfa = 1`).
    // 2. Interior face interpolates `rho_face`, `peos_face`, computes
    //    `peos_face / (rho_face * grav)` (distinct from `grav * rho_face`),
    //    and applies `min(Hp, alt_Hp)` even with `alt_scale_height_flag = false`.
    let mut m = StarModel::new(
        4,
        vec![cid("h1")],
        StarJobControls::default(),
        StarControls::default(),
    );
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.alt_scale_height_flag = false;
    }).unwrap();
    m.dq = vec![0.25, 0.25, 0.25, 0.25];
    m.cgrav = vec![1.0, 1.0, 0.0, 1.0];
    m.rho = vec![2.0, 4.0, 1.0, 1.0];
    m.peos = vec![8.0, 16.0, 1.0, 1.0];
    m.grav = vec![2.0, 1.0, 1.0, 1.0e-4];
    m.r = vec![1.0, 1.0, 1.0, 100.0];

    set_scale_height(&mut m);
    // k=0: Hp = 8 / (2 * 2) = 2, alt_Hp = sqrt(8 / 1) / 2 = sqrt(2) -> min = sqrt(2).
    let want_k0 = (8.0_f64 / 1.0).sqrt() / 2.0;
    assert_eq!(m.scale_height[0].to_bits(), want_k0.to_bits());
    // k=1: alfa = 0.5, rho_face = 3.0, peos_face = 12.0,
    // Hp = 12 / (3 * 1) = 4, alt_Hp = sqrt(12) / 3 ~ 1.1547 -> alt_Hp wins.
    let want_k1 = (12.0_f64 / 1.0).sqrt() / 3.0;
    assert_eq!(m.scale_height[1].to_bits(), want_k1.to_bits());
    // k=2: cgrav == 0 -> 0.0.
    assert_eq!(m.scale_height[2].to_bits(), 0.0_f64.to_bits());
    // k=3: peos_face = 1, rho_face = 1, grav = 1e-4 -> Hp = 1e4, alt_Hp = 1 -> 1.0.
    assert_eq!(m.scale_height[3].to_bits(), 1.0_f64.to_bits());

    // Under `set_final_vars` cadence (`skips.micro = true, skips.mlt = true,
    // skips.solver = false`), `set_hydro_vars_with_skips` must still refresh
    // `scale_height` via `set_scale_height` (leaving `scale_height_ad` alone)
    // and update `conv_vel = 3 * D_mix / (alpha_mlt * scale_height)` in `set_mixing_info`.
    let (mut zams, kz) = zams_with_cold_cache();
    set_vars(&mut zams).expect("warm ZAMS state");
    let stale_hp = zams.scale_height[kz] * 2.0;
    zams.scale_height[kz] = stale_hp;
    let expected_ad_val = zams.scale_height_ad[kz].val;
    zams.aux.mixing.okay_to_set_mixing_info = true;
    zams.d_mix[kz] = 1.0e12;
    zams.mlt_d[kz] = 1.0e12;
    set_hydro_vars_with_skips(
        &mut zams,
        true,
        true,
        SetHydroVarsSkips {
            micro: true,
            mlt: true,
            solver: false,
            reset_starting_vectors: false,
            ..SetHydroVarsSkips::default()
        },
    )
    .expect("set_final_vars skips.mlt path");

    let (alfa, beta) = zams.get_face_weights(kz).expect("face weights");
    let rho_f = alfa * zams.rho[kz] + beta * zams.rho[kz - 1];
    let peos_f = alfa * zams.peos[kz] + beta * zams.peos[kz - 1];
    let hp = peos_f / (rho_f * zams.grav[kz]);
    let alt_hp = (peos_f / zams.cgrav[kz]).sqrt() / rho_f;
    let want_hp = hp.min(alt_hp);
    assert_eq!(zams.scale_height[kz].to_bits(), want_hp.to_bits());
    assert_ne!(zams.scale_height[kz].to_bits(), stale_hp.to_bits());
    assert_eq!(
        zams.scale_height_ad[kz].val.to_bits(),
        expected_ad_val.to_bits()
    );
    let want_cv =
        3.0 * zams.d_mix[kz] / (zams.aux.mixing.alpha_mlt[kz] * want_hp);
    assert_eq!(zams.conv_vel[kz].to_bits(), want_cv.to_bits());
}

/// Upstream `remesh_for_RSP2` internal `setvars`
/// (`star/private/hydro_rsp2_support.f90:96-123`) passes explicit skip flags
/// (`skip_net`, `skip_neu`, `skip_grads`, `skip_rotation`, `skip_brunt`,
/// `skip_other_cgrav`, `skip_mixing_info`, `skip_set_cz_bdy_mass`, `skip_mlt`
/// all `.true.`, while `basic_vars`, `eos`, `kap`, `m_grav_and_grav`, and
/// `set_RSP2_vars` remain `.false.`). When `rotation_flag .and.
/// w_div_wc_flag` holds, `set_rotation_info` still runs
/// (`star/private/hydro_vars.f90:539`).
#[test]
fn remesh_for_rsp2_skips_match_upstream_hydro_rsp2_support_setvars() {
    let mut ctrl = StarControls {
        initial_mass: 1.0,
        zbase: 0.02,
        v_flag: true,
        rsp2_flag: true,
        ..StarControls::default()
    };
    let mut m =
        crate::load_zams_model(ctrl.clone(), StarJobControls::default())
            .expect("1 Msun ZAMS");
    m.dt = 100.0;
    let nz = m.nz;
    m.aux.rsp.resize(nz);
    m.save_start_values().expect("save_start_values");
    set_hydro_vars(&mut m, false, false).expect("warmup set_hydro_vars");
    m.aux.micro_cache.clear();
    m.micro_cache_hits = 0;
    m.micro_cache_misses = 0;

    // Enable options and hooks that would clobber state or fail if the
    // skipped routines were executed during `remesh_for_RSP2` `setvars`.
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_cgrav = true;
        ctl_mut.use_other_alpha_mlt = true;
        ctl_mut.use_other_momentum = true;
        ctl_mut.irradiation_flux = 1.0e11;
        ctl_mut.column_depth_for_irradiation = 1.0e3;
        ctl_mut.rotation_flag = true;
        ctl_mut.w_div_wc_flag = false;
        ctl_mut.calculate_brunt_b = true;
        ctl_mut.use_ledoux_criterion = true;
        ctl_mut.calculate_brunt_n2 = true;
        ctl_mut.mix_wind.use_t_tau_gradr_factor = true;
        ctl_mut.mix_wind.make_gradr_sticky_in_solver_iters = true;
    }).unwrap();
    m.aux.mixing.okay_to_set_mixing_info = true;
    m.aux.mixing.have_new_generation = true;

    let k = nz / 2;
    let half_cgrav = 0.5 * spyres_const::STANDARD_CGRAV;
    m.cgrav[..nz].fill(half_cgrav);
    m.eps_nuc[k] = 1234.5;
    m.non_nuc_neu[k] = -7.75e-3;
    m.aux.irradiation_heat[k] = 42.25;
    m.omega[k] = 1.25e-4;
    m.aux.i_rot[k] = 3.5e18;
    m.aux.fp_rot[k] = 0.9125;
    m.aux.ft_rot[k] = 0.9625;
    m.brunt_b[k] = 0.03125;
    m.aux.mixing.gradl_composition_term[k] = 0.015625;
    m.brunt_n2[k] = 2.5e-5;
    m.conv_vel[k] = 9876.5;
    m.d_mix[k] = 1.25e12;
    m.mixing_type[k] = MixingType::OvershootMixing;
    m.aux.mixing.mlt_mixing_type[k] = MixingType::ThermohalineMixing;
    m.gradt[k] = 0.4321;
    m.aux.mixing.gradt_sub_grada[k] = 0.1234;
    m.aux.mixing.alpha_mlt[k] = 2.75;
    m.aux.mixing.gradr_factor[k] = 1.375;
    m.aux.fixed_gradr_sticky[k] = true;
    m.mlt_vc[k] = 5432.1;
    m.aux.abs_du_div_cs[k] = 0.42;
    m.aux.mixing.cz_bot_mass = vec![1.1e32];
    m.aux.mixing.cz_top_mass = vec![2.2e32];

    // Sentinels for active evaluations (`eos`, `kap`, `m_grav_and_grav`,
    // `set_RSP2_vars`).
    m.peos[k] = -1.0;
    m.opacity[k] = -1.0;
    m.m_grav[k] = -1.0;
    m.grav[k] = -1.0;
    m.aux.rsp.y_face_rsp[k] = -999.0;

    let want_eps_nuc = m.eps_nuc[k].to_bits();
    let neu_sentinel = (-7.75e-3_f64).to_bits();
    assert_eq!(m.non_nuc_neu[k].to_bits(), neu_sentinel);
    let want_irrad = m.aux.irradiation_heat[k].to_bits();
    let want_omega = m.omega[k].to_bits();
    let want_irot = m.aux.i_rot[k].to_bits();
    let want_fprot = m.aux.fp_rot[k].to_bits();
    let want_ftrot = m.aux.ft_rot[k].to_bits();
    let want_brunt_b = m.brunt_b[k].to_bits();
    let want_gradl_comp = m.aux.mixing.gradl_composition_term[k].to_bits();
    let want_brunt_n2 = m.brunt_n2[k].to_bits();
    let want_conv_vel = m.conv_vel[k].to_bits();
    let want_d_mix = m.d_mix[k].to_bits();
    let want_gradt = m.gradt[k].to_bits();
    let want_gradt_sub = m.aux.mixing.gradt_sub_grada[k].to_bits();
    let want_alpha_mlt = m.aux.mixing.alpha_mlt[k].to_bits();
    let want_gradr_fac = m.aux.mixing.gradr_factor[k].to_bits();
    let want_mlt_vc = m.mlt_vc[k].to_bits();
    let want_abs_du = m.aux.abs_du_div_cs[k].to_bits();

    set_hydro_vars_with_skips(
        &mut m,
        true,
        true,
        SetHydroVarsSkips::remesh_for_rsp2(),
    )
    .expect("remesh_for_rsp2 skips");

    // All explicitly skipped arrays remain bit-identical.
    assert_eq!(m.eps_nuc[k].to_bits(), want_eps_nuc);
    // `remesh_for_rsp2` passes `skip_neu = true, skip_kap = false`, so upstream
    // `do1_neu_kap` still evaluates `do_neu` (`micro.f90:104-105, 221-236`).
    assert_ne!(m.non_nuc_neu[k].to_bits(), neu_sentinel);
    assert!(m.non_nuc_neu[k] >= 0.0);
    assert_eq!(m.cgrav[k].to_bits(), half_cgrav.to_bits());
    assert_eq!(m.aux.irradiation_heat[k].to_bits(), want_irrad);
    assert_eq!(m.omega[k].to_bits(), want_omega);
    assert_eq!(m.aux.i_rot[k].to_bits(), want_irot);
    assert_eq!(m.aux.fp_rot[k].to_bits(), want_fprot);
    assert_eq!(m.aux.ft_rot[k].to_bits(), want_ftrot);
    assert_eq!(m.brunt_b[k].to_bits(), want_brunt_b);
    assert_eq!(
        m.aux.mixing.gradl_composition_term[k].to_bits(),
        want_gradl_comp
    );
    assert_eq!(m.brunt_n2[k].to_bits(), want_brunt_n2);
    assert_eq!(m.conv_vel[k].to_bits(), want_conv_vel);
    assert_eq!(m.d_mix[k].to_bits(), want_d_mix);
    assert_eq!(m.mixing_type[k], MixingType::OvershootMixing);
    assert_eq!(
        m.aux.mixing.mlt_mixing_type[k],
        MixingType::ThermohalineMixing
    );
    assert_eq!(m.gradt[k].to_bits(), want_gradt);
    assert_eq!(m.aux.mixing.gradt_sub_grada[k].to_bits(), want_gradt_sub);
    assert_eq!(m.aux.mixing.alpha_mlt[k].to_bits(), want_alpha_mlt);
    assert_eq!(m.aux.mixing.gradr_factor[k].to_bits(), want_gradr_fac);
    assert!(m.aux.fixed_gradr_sticky[k]);
    assert_eq!(m.mlt_vc[k].to_bits(), want_mlt_vc);
    assert_eq!(m.aux.abs_du_div_cs[k].to_bits(), want_abs_du);
    assert_eq!(m.aux.mixing.cz_bot_mass, vec![1.1e32]);
    assert_eq!(m.aux.mixing.cz_top_mass, vec![2.2e32]);

    // Active parts still ran: `eos`, `kap`, `set_m_grav_and_grav` (using
    // the un-overwritten `cgrav`), and `set_RSP2_vars`.
    assert!(m.peos[k] > 0.0);
    assert!(m.opacity[k] > 0.0);
    assert!(m.m_grav[k] > 0.0);
    assert!(m.grav[k] > 0.0);
    assert_ne!(m.aux.rsp.y_face_rsp[k].to_bits(), (-999.0_f64).to_bits());

    // Upstream `hydro_vars.f90:539`: with `w_div_wc_flag = .true.`,
    // `set_rotation_info` still executes even when `skip_rotation = .true.`.
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.w_div_wc_flag = true;
    }).unwrap();
    m.non_nuc_neu[k] = -7.75e-3;
    set_hydro_vars_with_skips(
        &mut m,
        true,
        true,
        SetHydroVarsSkips::remesh_for_rsp2(),
    )
    .expect("remesh_for_rsp2 skips with w_div_wc_flag");
    assert_ne!(m.aux.fp_rot[k].to_bits(), want_fprot);
    assert_ne!(m.non_nuc_neu[k].to_bits(), neu_sentinel);
    assert!(m.non_nuc_neu[k] >= 0.0);
    assert_eq!(m.cgrav[k].to_bits(), half_cgrav.to_bits());

    // Also check the non-`RSP2_flag` `set_mlt_vars` / `set_mixing_info`
    // skip gates and verify `skip_neu` did not poison the micro cache.
    ctrl.rsp2_flag = false;
    let mut m2 = crate::load_zams_model(ctrl, StarJobControls::default())
        .expect("1 Msun ZAMS non-rsp2");
    m2.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.calculate_brunt_n2 = true;
        ctl_mut.mix_wind.use_t_tau_gradr_factor = true;
    }).unwrap();
    m2.aux.mixing.okay_to_set_mixing_info = true;
    m2.aux.mixing.have_new_generation = true;
    let k2 = m2.nz / 2;
    m2.non_nuc_neu[k2] = -77.5;
    m2.brunt_n2[k2] = 0.0125;
    m2.gradt[k2] = 0.4321;
    m2.mlt_vc[k2] = 5432.1;
    m2.mixing_type[k2] = MixingType::OvershootMixing;
    m2.aux.mixing.cz_bot_mass = vec![3.3e32];
    set_hydro_vars_with_skips(
        &mut m2,
        true,
        true,
        SetHydroVarsSkips::remesh_for_rsp2(),
    )
    .expect("non-rsp2 remesh skips");
    assert!(m2.non_nuc_neu[k2] >= 0.0);
    assert_ne!(m2.non_nuc_neu[k2].to_bits(), (-77.5_f64).to_bits());
    let neu_after_remesh = m2.non_nuc_neu[k2].to_bits();
    assert_eq!(m2.brunt_n2[k2].to_bits(), 0.0125_f64.to_bits());
    assert_eq!(m2.gradt[k2].to_bits(), 0.4321_f64.to_bits());
    assert_eq!(m2.mlt_vc[k2].to_bits(), 5432.1_f64.to_bits());
    assert_eq!(m2.mixing_type[k2], MixingType::OvershootMixing);
    assert_eq!(m2.aux.mixing.cz_bot_mass, vec![3.3e32]);

    // Un-skipped `set_vars` must match the cached `non_nuc_neu` bit-identically,
    // while `skip_kap = true && skip_neu = true` skips `do1_neu_kap` cleanly.
    set_vars(&mut m2).expect("set_vars after remesh_for_rsp2");
    assert_eq!(m2.non_nuc_neu[k2].to_bits(), neu_after_remesh);
    m2.non_nuc_neu[k2] = -77.5;
    crate::micro::cache::eval_raw_microphysics(
        &mut m2, true, true, false, true, true,
    )
    .expect("skip_kap && skip_neu skips do1_neu_kap");
    assert_eq!(m2.non_nuc_neu[k2].to_bits(), (-77.5_f64).to_bits());
}

/// Upstream `update_vars` clears `mixing_type` to `no_mixing` and
/// `adjust_mlt_gradT_fraction` to `-1` (`star/private/hydro_vars.f90:225-236`)
/// before calling `set_hydro_vars` and `other_adjust_mlt_gradT_fraction`,
/// so faces left untouched by the hook do not inherit stale blend
/// fractions from an earlier evaluation (#971).
#[test]
fn update_vars_resets_stale_adjust_mlt_gradt_fraction_and_mixing_type_before_mlt(
) {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    struct SelectiveGradtHook {
        k_keep: usize,
        fraction: f64,
        saw_reset_state: Arc<AtomicBool>,
    }

    impl crate::state::aux_hooks::OtherAdjustMltGradtFractionHook
        for SelectiveGradtHook
    {
        fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
            let nz = model.nz;
            let all_reset = model.mixing_type[..nz]
                .iter()
                .all(|&mt| mt == MixingType::NoMixing)
                && model.aux.mixing.adjust_mlt_gradt_fraction[..nz]
                    .iter()
                    .all(|&f| f.to_bits() == (-1.0_f64).to_bits());
            self.saw_reset_state.store(all_reset, Ordering::Relaxed);
            model.aux.mixing.adjust_mlt_gradt_fraction[self.k_keep] =
                self.fraction;
            Ok(())
        }
    }

    let (mut m, k_keep) = zams_with_cold_cache();
    let k_other = (k_keep + 1).min(m.nz - 1);
    assert_ne!(k_keep, k_other);
    let saw_reset_state = Arc::new(AtomicBool::new(false));
    m.aux.other_adjust_mlt_gradt_fraction = Some(
        crate::state::aux_hooks::OtherAdjustMltGradtFractionHandle::new(
            SelectiveGradtHook {
                k_keep,
                fraction: 0.25,
                saw_reset_state: Arc::clone(&saw_reset_state),
            },
        ),
    );

    m.aux.mixing.adjust_mlt_gradt_fraction.fill(0.42);
    m.mixing_type.fill(MixingType::MinimumMixing);
    set_vars(&mut m).expect("set_vars resets stale gradT fraction");
    assert!(
        saw_reset_state.load(Ordering::Relaxed),
        "hook must observe mixing_type == NoMixing and adjust_mlt_gradt_fraction == -1"
    );
    assert_eq!(
        m.aux.mixing.adjust_mlt_gradt_fraction[k_keep].to_bits(),
        0.25_f64.to_bits()
    );
    assert_eq!(
        m.aux.mixing.adjust_mlt_gradt_fraction[k_other].to_bits(),
        (-1.0_f64).to_bits()
    );

    // `set_hydro_vars_keep_rotation_info` also acts as `update_vars`.
    m.aux.mixing.adjust_mlt_gradt_fraction[k_other] = 0.77;
    set_hydro_vars_keep_rotation_info(&mut m)
        .expect("set_hydro_vars_keep_rotation_info");
    assert_eq!(
        m.aux.mixing.adjust_mlt_gradt_fraction[k_other].to_bits(),
        (-1.0_f64).to_bits()
    );

    // With `rsp_flag` set, the reset runs only while `doing_finish_load_model`
    // (`star/private/hydro_vars.f90:225`).
    m.aux.other_adjust_mlt_gradt_fraction = None;
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp_flag = true;
    }).unwrap();
    m.aux.doing_finish_load_model = true;
    m.aux.mixing.adjust_mlt_gradt_fraction.fill(0.55);
    m.mixing_type.fill(MixingType::MinimumMixing);
    set_hydro_vars(&mut m, false, false)
        .expect("RSP finish_load_model still resets");
    assert_eq!(
        m.aux.mixing.adjust_mlt_gradt_fraction[k_other].to_bits(),
        (-1.0_f64).to_bits()
    );
}

/// Upstream skips the `update_vars` reset when `skip_mixing_info` holds
/// (solver evaluations and `!okay_to_set_mixing_info`,
/// `star/private/hydro_vars.f90:82,232`; `solver_support.f90:834-835`), when
/// `RSP_flag && !doing_finish_load_model` (`hydro_vars.f90:225`), and in
/// direct `set_hydro_vars` callers such as `set_final_vars`
/// (`hydro_vars.f90:91-164`).
#[test]
fn solver_rsp_locked_and_set_final_vars_preserve_adjust_mlt_gradt_fraction() {
    let (mut m, k) = zams_with_cold_cache();
    let sentinel = 0.37_f64;

    // Solver (`doing_struct_burn_mix`) skips mixing info.
    m.aux.mixing.adjust_mlt_gradt_fraction.fill(sentinel);
    solver_set_hydro_vars(&mut m);
    assert_eq!(
        m.aux.mixing.adjust_mlt_gradt_fraction[k].to_bits(),
        sentinel.to_bits()
    );

    // `!okay_to_set_mixing_info` sets `skip_mixing_info = .true.`.
    m.aux.mixing.okay_to_set_mixing_info = false;
    set_vars(&mut m).expect("locked mixing info");
    assert_eq!(
        m.aux.mixing.adjust_mlt_gradt_fraction[k].to_bits(),
        sentinel.to_bits()
    );
    m.aux.mixing.okay_to_set_mixing_info = true;

    // `RSP_flag` outside `finish_load_model`.
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp_flag = true;
    }).unwrap();
    m.aux.doing_finish_load_model = false;
    set_hydro_vars(&mut m, false, false).expect("RSP step preserves");
    assert_eq!(
        m.aux.mixing.adjust_mlt_gradt_fraction[k].to_bits(),
        sentinel.to_bits()
    );
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp_flag = false;
    }).unwrap();

    // Direct `set_hydro_vars` callers such as `set_final_vars`.
    set_hydro_vars_with_skips(
        &mut m,
        false,
        false,
        SetHydroVarsSkips {
            micro: true,
            mlt: true,
            keep_rotation_info: true,
            skip_update_vars_mixing_reset: true,
            ..SetHydroVarsSkips::default()
        },
    )
    .expect("set_final_vars skip path preserves");
    assert_eq!(
        m.aux.mixing.adjust_mlt_gradt_fraction[k].to_bits(),
        sentinel.to_bits()
    );

    // `remesh_for_RSP2` sets `skip_mixing_info = .true.` and
    // `skip_update_vars_mixing_reset = true`, preserving both arrays.
    m.mixing_type[k] = MixingType::OvershootMixing;
    set_hydro_vars_with_skips(
        &mut m,
        true,
        true,
        SetHydroVarsSkips::remesh_for_rsp2(),
    )
    .expect("remesh_for_rsp2 skip path preserves");
    assert_eq!(m.mixing_type[k], MixingType::OvershootMixing);
    assert_eq!(
        m.aux.mixing.adjust_mlt_gradt_fraction[k].to_bits(),
        sentinel.to_bits()
    );
}

#[test]
fn test_set_vars_if_needed_set_final_vars_unpack_xh_and_set_grads_parity() {
    let mut m = crate::load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            calculate_brunt_b: true,
            use_ledoux_criterion: true,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load 1 Msun ZAMS");
    let nz = m.nz;
    let k = nz / 2;

    // 1. `unpack_xh` syncs scalar state from `xh`.
    let base = k * m.layout.nvar_hydro;
    let delta_lnd = 1.0e-5;
    m.xh[base + m.layout.i_lnd] += delta_lnd;
    let want_lnd = m.xh[base + m.layout.i_lnd];
    super::unpack_xh(&mut m).expect("unpack_xh");
    assert_eq!(m.lnd[k].to_bits(), want_lnd.to_bits());
    assert_eq!(m.rho[k].to_bits(), spyres_math::exp(want_lnd).to_bits());

    // 2. `set_vars_if_needed` no-ops when `!need_to_setvars`, runs when set.
    m.aux.need_to_setvars = false;
    let sentinel_r_start = m.aux.r_start[k];
    m.xh[base + m.layout.i_lnr] += 1.0e-5;
    super::set_vars_if_needed(&mut m).expect("set_vars_if_needed skip");
    assert_eq!(m.aux.r_start[k].to_bits(), sentinel_r_start.to_bits());

    m.aux.need_to_setvars = true;
    super::set_vars_if_needed(&mut m).expect("set_vars_if_needed active");
    assert_eq!(
        m.aux.r_start[k].to_bits(),
        spyres_math::exp(m.ln_r[k]).to_bits()
    );

    // 3. `compute_smoothed_brunt_b` and `try_set_grads` unknown `chem_id` error.
    m.aux.mixing.unsmoothed_brunt_b[k] = 0.04;
    crate::mix::mixing_state::compute_smoothed_brunt_b(&mut m);
    assert!(m.aux.smoothed_brunt_b[k].is_finite());

    m.aux.need_to_setvars = false;
    super::set_final_vars(&mut m, 1.0).expect("set_final_vars skip");
    super::update_vars(&mut m).expect("update_vars");
    super::set_some_vars(
        &mut m, true, true, true, true, true, true, true, true,
    )
    .expect("set_some_vars all skips");

    let mut bad_chem = m.clone();
    bad_chem.chem_id[0] = 999_999;
    let err_chem = crate::mix::mixing_state::try_set_grads(&mut bad_chem)
        .expect_err("unknown chem_id in try_set_grads must fail");
    assert!(matches!(err_chem, StarError::MicrophysicsError(_)));

    // 4. `set_teff` succeeds and `get_surf_pt` flags bad `tau_surf`.
    crate::hydro::brunt_surf::set_teff(&mut m).expect("set_teff");
    assert!(m.surf_pt.ln_t.is_finite() && m.surf_pt.ln_p.is_finite());

    let teff = m.teff;
    m.tau_base = f64::NAN;
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.stop_for_bad_nums = true;
    }).unwrap();
    let err_tau = crate::hydro::brunt_surf::get_surf_pt(&mut m, teff)
        .expect_err("NaN tau_surf with stop_for_bad_nums must abort");
    assert!(matches!(err_tau, StarError::InvalidInput(_)));

    // 5. `#1349`: `do1_mlt_2` and `face_dv_and_energy` read stored `r` and
    //    `rho_start` rather than recomputing `exp(ln_r)` / `exp(lnd_start)`.
    let mut m_r = crate::load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load ZAMS");
    super::set_hydro_vars(&mut m_r, false, false).expect("set_hydro_vars");
    let kf = m_r.nz / 2;
    let _ = super::do1_mlt_2(&mut m_r, kf, None, None).expect("mlt base");
    let scale_h_base = m_r.scale_height[kf];
    assert!(scale_h_base > 0.0);
    m_r.r[kf] *= 1.01;
    let _ = super::do1_mlt_2(&mut m_r, kf, None, None).expect("mlt stored r");
    assert_ne!(m_r.scale_height[kf].to_bits(), scale_h_base.to_bits());

    let rho_0 = m_r.rho[kf];
    let rho_f = crate::state::star_ad::StarAdOrder1::from_dlnd_dlnt_00(
        rho_0, rho_0, 0.0,
    );
    m_r.aux.rho_start[kf] = 0.9 * rho_0;
    let (dv_a, _) = super::face_dv_and_energy(&m_r, kf, Some((1.0, 0.0)), rho_f);
    assert!((dv_a.val - (1.0 / rho_0 - 1.0 / (0.9 * rho_0))).abs() < 1.0e-12);
}

#[test]
fn face_dv_and_energy_reads_cached_for_partials_after_eos_d_dlnd_updates() {
    let mut m = crate::load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load ZAMS");
    super::set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    let kf = (m.nz / 2).max(1);
    let alfa = 0.6;
    let beta_w = 0.4;
    let rho_f = crate::state::star_ad::StarAdOrder1::constant(m.rho[kf]);
    let want_00_dd = m.aux.de_drho_for_partials[kf] * m.rho[kf] * alfa;
    let want_m1_dd = m.aux.de_drho_for_partials[kf - 1] * m.rho[kf - 1] * beta_w;
    let want_00_dt = m.aux.cv_for_partials[kf] * m.t[kf] * alfa;
    let want_m1_dt = m.aux.cv_for_partials[kf - 1] * m.t[kf - 1] * beta_w;

    // Simulate trial `eval_eos` updating `eos_d_dlnd`/`eos_d_dlnt` in-place
    // during `predictive_mix` while `for_partials` stays cached (#558).
    m.eos_d_dlnd[kf][spyres_eos::I_LN_E] *= 1.37;
    m.eos_d_dlnd[kf - 1][spyres_eos::I_LN_E] *= 0.73;
    m.eos_d_dlnt[kf][spyres_eos::I_LN_E] *= 1.19;
    m.eos_d_dlnt[kf - 1][spyres_eos::I_LN_E] *= 0.81;

    let (_, e_f) = super::face_dv_and_energy(&m, kf, Some((alfa, beta_w)), rho_f);
    assert_eq!(e_f.d1[I_LND_00].to_bits(), want_00_dd.to_bits());
    assert_eq!(e_f.d1[I_LND_M1].to_bits(), want_m1_dd.to_bits());
    assert_eq!(
        e_f.d1[crate::state::star_ad::I_LNT_00].to_bits(),
        want_00_dt.to_bits()
    );
    assert_eq!(
        e_f.d1[crate::state::star_ad::I_LNT_M1].to_bits(),
        want_m1_dt.to_bits()
    );
}

#[test]
fn test_m4_b3_vars_tdc_eq_scale_and_scale_height_nan_parity() {
    // 1. `wrap_peos_m1(model, 0)` returns zero instead of underflowing
    //    (`star/private/auto_diff_support.f90:550-560`).
    let mut m = crate::load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load ZAMS");
    super::set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    assert_eq!(crate::hydro::momentum::wrap_peos_m1(&m, 0).val, 0.0);

    // 2. `Get_results` calls `compute_tdc_Eq_div_w_face` and writes `eq_ad`/
    //    `eq_rsp` before bailing out on `bad_params`
    //    (`star/private/turb_support.f90:236-243,292-295`).
    let mut m_eq = m.clone();
    m_eq.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.v_flag = true;
        ctl_mut.mlt_option = MltOption::Tdc;
        ctl_mut.tdc_alpha_m = 0.5;
    }).unwrap();
    m_eq.dt = 1.0e4;
    m_eq.aux.have_mlt_vc = true;
    let nz = m_eq.nz;
    m_eq.v = vec![1.0e3; nz];
    m_eq.v_start = vec![1.0e3; nz];
    m_eq.aux.mlt_vc_old = vec![1.0e4; nz];
    m_eq.mlt_vc = vec![1.0e4; nz];
    m_eq.mlt_vc_ad = vec![StarAdOrder1::constant(1.0e4); nz];
    m_eq.opacity[1] = 0.0; // triggers `bad_params`
    m_eq.aux.rsp.eq_rsp = vec![123.0; nz];
    let _ = super::do1_mlt_2(&mut m_eq, 1, None, None).expect("do1_mlt_2");
    assert_ne!(m_eq.aux.rsp.eq_rsp[1], 123.0);

    // 3. `set_scale_height` (`star_utils.o:c9b4`) preserves finite `hp` when
    //    `alt_hp` is `NaN` (`minsd %xmm4, %xmm0`, `dst = alt_hp`, `src = hp`).
    let mut m_hp = m;
    m_hp.cgrav[0] = -1.0; // enters `cgrav <= 0` arm -> alt_hp = r[0]
    m_hp.r[0] = f64::NAN;
    m_hp.peos[0] = 1.0e15;
    m_hp.rho[0] = 1.0;
    m_hp.grav[0] = 1.0e4;
    super::set_scale_height(&mut m_hp);
    assert_eq!(m_hp.scale_height[0], 1.0e11);
}

/// Sticky mode reached without `make_gradr_sticky_in_solver_iters` reads a
/// logical array nothing has set (`turb_info.f90:57,220`,
/// `hydro_vars.f90:568-570`); that is an explicit error, and the option
/// being set is not (#169, #1491).
#[test]
fn fixed_gradr_read_without_the_clearing_option_is_an_explicit_error() {
    let mut m = StarModel::new(
        3,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.make_gradr_sticky_in_solver_iters = false;
    }).unwrap();
    let err = check_fixed_gradr_defined(&m, "turb_info.f90:220")
        .unwrap_err()
        .to_string();
    assert!(err.contains("turb_info.f90:220") && err.contains("#1491"));
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.make_gradr_sticky_in_solver_iters = true;
    }).unwrap();
    check_fixed_gradr_defined(&m, "turb_info.f90:220").unwrap();
}

/// Through the real `turb_info.f90:220` caller: sticky mode reached by
/// `min_logT_for_make_gradr_sticky_in_solver_iters` alone is an explicit
/// error from `do1_mlt_2`, and `zero_when_allocate` (the array is `.false.`,
/// `alloc.f90:2269-2270`) or `make_gradr_sticky_in_solver_iters` make it a
/// defined read (#1516, #1491).
#[test]
fn do1_mlt_2_sticky_by_min_logt_alone_errors_unless_the_array_is_defined() {
    let mut base = crate::load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load ZAMS");
    super::set_hydro_vars(&mut base, false, false).expect("set_hydro_vars");
    let k = base.nz / 2;
    base.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.make_gradr_sticky_in_solver_iters = false;
        ctl_mut.mix_wind.min_logt_for_make_gradr_sticky_in_solver_iters = 0.0;
        ctl_mut.mix_wind.zero_when_allocate = false;
    })
    .unwrap();

    let mut m = base.clone();
    let err = super::do1_mlt_2(&mut m, k, None, None).unwrap_err();
    assert!(err.to_string().contains("turb_info.f90:220"), "{err}");

    let mut m = base.clone();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.zero_when_allocate = true;
    }).unwrap();
    super::do1_mlt_2(&mut m, k, None, None).expect("defined .false.");

    let mut m = base;
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.make_gradr_sticky_in_solver_iters = true;
    }).unwrap();
    super::do1_mlt_2(&mut m, k, None, None).expect("cleared by hydro_vars");
}

/// A 1 Msun ZAMS model after `set_hydro_vars`, and an interior face.
fn zams_hydro() -> (StarModel, usize) {
    let (mut m, k) = zams_with_cold_cache();
    set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    (m, k)
}

/// `MLT_option = 'none'` bails in `Get_results` with no mixing and
/// `gradT = gradr` (`star/private/turb_support.f90:283-294`).
#[test]
fn mlt_option_none_gives_no_mixing_with_gradt_equal_gradr() {
    let (mut m, k) = zams_hydro();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mlt_option = MltOption::None;
    }).unwrap();
    do1_mlt_2(&mut m, k, None, None).expect("none");
    assert_eq!(m.aux.mixing.mlt_mixing_type[k], MixingType::NoMixing);
    assert_eq!(m.mlt_d[k].to_bits(), 0);
    assert_eq!(m.aux.mixing.mlt_gradt[k].to_bits(), m.gradr[k].to_bits());
}

/// Returns a fixed `other_mlt_results` output.
struct FixedMltResults;

impl crate::state::aux_hooks::OtherMltResultsHook for FixedMltResults {
    fn call(
        &self,
        _model: &StarModel,
        args: &crate::state::aux_hooks::OtherMltResultsArgs,
    ) -> Result<spyres_turb::TurbOutput<StarAdOrder1>, StarError> {
        Ok(spyres_turb::TurbOutput {
            gamma: StarAdOrder1::constant(0.0),
            grad_t: args.grada,
            y_face: StarAdOrder1::constant(0.0),
            conv_vel: StarAdOrder1::constant(1.0e4),
            d: StarAdOrder1::constant(1.0e10),
            mixing_type: MixingType::ConvectiveMixing,
        })
    }
}

/// `use_other_mlt_results` calls `other_mlt_results` in place of
/// `Get_results`; the default `null_other_mlt_results` leaves its outputs
/// unset (`star/private/turb_support.f90:176-181`).
#[test]
fn use_other_mlt_results_calls_hook_and_errors_without_one() {
    let (mut m, k) = zams_hydro();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_mlt_results = true;
    }).unwrap();
    assert!(matches!(
        do1_mlt_2(&mut m, k, None, None),
        Err(StarError::InvalidInput(_))
    ));
    m.aux.other_mlt_results = Some(
        crate::state::aux_hooks::OtherMltResultsHandle::new(FixedMltResults),
    );
    do1_mlt_2(&mut m, k, None, None).expect("hook");
    assert_eq!(
        m.aux.mixing.mlt_mixing_type[k],
        MixingType::ConvectiveMixing
    );
    assert_eq!(m.mlt_d[k].to_bits(), 1.0e10f64.to_bits());
    assert_eq!(
        m.aux.mixing.mlt_gradt[k].to_bits(),
        m.aux.mixing.grada_face[k].to_bits()
    );
}

/// `use_rsp_form_of_scale_height` (`star/private/star_utils.f90:4001-4004`),
/// and its combination with `alt_scale_height_flag`, which reads unset `P`
/// and `rho` (`:4009-4016`).
#[test]
fn rsp_form_scale_height_and_alt_flag_combination() {
    let (mut m, k) = zams_hydro();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_rsp_form_of_scale_height = true;
        ctl_mut.mix_wind.alt_scale_height_flag = false;
    }).unwrap();
    do1_mlt_2(&mut m, k, None, None).expect("rsp form");
    let (alfa, beta) = m.get_face_weights(k).expect("face weights");
    let grav = m.cgrav[k] * m.m_grav[k] / (m.r[k] * m.r[k]);
    let expected = (alfa * m.peos[k] / m.rho[k]
        + beta * m.peos[k - 1] / m.rho[k - 1])
        / grav;
    assert!(
        (m.scale_height[k] - expected).abs() <= 1.0e-14 * expected,
        "{} vs {expected}",
        m.scale_height[k]
    );
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.alt_scale_height_flag = true;
    }).unwrap();
    assert!(matches!(
        do1_mlt_2(&mut m, k, None, None),
        Err(StarError::InvalidInput(_))
    ));
}

/// `include_mlt_Pturb_in_thermodynamic_gradients` scales `grada_face` by
/// `(P + Pturb)/(P*(1 + Pturb/(P*Gamma1)))` (`star_utils.f90:3953-3959`).
#[test]
fn mlt_pturb_changes_grada_face_only_when_enabled() {
    let (mut m, k) = zams_hydro();
    do1_mlt_2(&mut m, k, None, None).expect("base");
    let base = m.aux.mixing.grada_face[k];
    m.aux.have_mlt_vc = true;
    m.aux.okay_to_set_mlt_vc = true;
    m.aux.mlt_vc_old = vec![1.0e5; m.nz];
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mlt_pturb_factor = 1.0;
    }).unwrap();
    do1_mlt_2(&mut m, k, None, None).expect("factor without control");
    assert_eq!(m.aux.mixing.grada_face[k].to_bits(), base.to_bits());
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.include_mlt_pturb_in_thermodynamic_gradients = true;
    }).unwrap();
    do1_mlt_2(&mut m, k, None, None).expect("pturb");
    let (alfa, beta) = m.get_face_weights(k).expect("face weights");
    let p = alfa * m.peos[k] + beta * m.peos[k - 1];
    let rho = alfa * m.rho[k] + beta * m.rho[k - 1];
    let g1 = alfa * m.gamma1[k] + beta * m.gamma1[k - 1];
    let pt = 1.0e10 * rho / 3.0;
    let expected = base * (p + pt) / (p * (1.0 + pt / (p * g1)));
    let got = m.aux.mixing.grada_face[k];
    assert!(
        (got - expected).abs() <= 1.0e-13 * expected,
        "{got} vs {expected}"
    );
    assert_ne!(got.to_bits(), base.to_bits());
}

/// `include_mlt_in_velocity_time_centering` time-centres `L` in
/// `get_gradr_face` (`star/private/star_utils.f90:3973-3982`) and `P`, `L`,
/// `r` in `do1_mlt_eval` (`star/private/turb_support.f90:139-158`), reading
/// `Peos_face_start` saved by `save_start_values`
/// (`star/private/struct_burn_mix.f90:300`).
#[test]
fn mlt_velocity_time_centering_reads_start_values() {
    let (mut m, k) = zams_hydro();
    do1_mlt_2(&mut m, k, None, None).expect("base");
    let base_gradr = m.gradr[k];
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.include_mlt_in_velocity_time_centering = true;
    }).unwrap();
    m.aux.peos_face_start.clear();
    assert!(matches!(
        do1_mlt_2(&mut m, k, None, None),
        Err(StarError::InvalidInput(_))
    ));
    m.save_start_values().expect("save_start_values");
    let (alfa, beta) = m.get_face_weights(k).expect("face weights");
    assert_eq!(
        m.aux.peos_face_start[k].to_bits(),
        (alfa * m.peos[k] + beta * m.peos[k - 1]).to_bits()
    );
    assert_eq!(m.aux.peos_face_start[0].to_bits(), m.peos[0].to_bits());
    // Without velocity time centring both thetas are 1: unchanged.
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.using_velocity_time_centering = false;
    }).unwrap();
    do1_mlt_2(&mut m, k, None, None).expect("theta = 1");
    assert_eq!(m.gradr[k].to_bits(), base_gradr.to_bits());
    // `L_theta = 1/2` with `L_start = 0` halves `L`, hence `gradr`.
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.using_velocity_time_centering = true;
        ctl_mut.include_l_in_velocity_time_centering = true;
        ctl_mut.l_theta_for_velocity_time_centering = 0.5;
        ctl_mut.max_logt_for_include_p_and_l_in_velocity_time_centering =
            1.0e99;
    })
    .unwrap();
    m.lum_start[k] = 0.0;
    do1_mlt_2(&mut m, k, None, None).expect("L_theta = 1/2");
    assert_eq!(m.gradr[k].to_bits(), (0.5 * base_gradr).to_bits());
}

/// `get_gradT` at `k = 0` (`star/private/turb_support.f90:58-108`):
/// below the Ledoux gradient `Get_results` returns `gradT = gradr` with no
/// mixing; above it `set_MLT` gives a convective `gradT` between `grada` and
/// `gradr`; and `k = 0 < TDC_num_outermost_cells_forced_nonturbulent`
/// forces no mixing (`:434-443`).
#[test]
fn test_get_grad_t_for_model_radiative_convective_and_forced_k0() {
    let (mut model, _) = zams_hydro();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mlt_option = MltOption::Cox;
    }).unwrap();
    let (r, l, t, p, kap, rho) = (6.0e10, 3.8e33, 1.0e6, 1.0e14, 1.0, 0.1);
    let (chi_rho, chi_t, cp, grada, hp) = (1.0, 1.0, 3.0e8, 0.4, 1.0e9);
    let vals = |gradr: f64| {
        [r, l, t, p, kap, rho, chi_rho, chi_t, cp, gradr, grada, hp]
    };
    let call = |m: &mut StarModel, gradr: f64| {
        get_grad_t_for_model(
            m,
            MltOption::Cox,
            vals(gradr),
            0,
            0.7,
            6.674e-8,
            1.989e33,
            0.0,
            2.0,
        )
        .expect("get_gradT")
    };
    let (mix, out) = call(&mut model, 0.3);
    assert_eq!(mix, MixingType::NoMixing);
    assert_eq!(out[0].to_bits(), 0.3_f64.to_bits());
    let (mix, out) = call(&mut model, 0.8);
    assert_eq!(mix, MixingType::ConvectiveMixing);
    assert!(out[0] > grada && out[0] < 0.8, "gradT = {}", out[0]);
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.mix_wind.tdc_num_outermost_cells_forced_nonturbulent = 1.0;
        })
        .unwrap();
    let (mix, out) = call(&mut model, 0.8);
    assert_eq!(mix, MixingType::NoMixing);
    assert_eq!(out[0].to_bits(), 0.8_f64.to_bits());
}
