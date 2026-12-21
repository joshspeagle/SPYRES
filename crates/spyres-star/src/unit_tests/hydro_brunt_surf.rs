// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `hydro/brunt_surf.rs`.

use crate::controls::{
    AtmIrradiatedOpacity, AtmOption, AtmTTauOpacity, StarControls, StarError,
    StarJobControls,
};
use crate::hydro::brunt_surf::eval_surf_bc;
use crate::hydro::vars::set_hydro_vars;
use crate::init::zams::load_zams_model;
use crate::state::model::StarModel;

fn load_1m_zams_with_hydro() -> crate::state::model::StarModel {
    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model
}

/// Returns a fixed surface `(lnT, lnP)` with zero partials, as
/// `star/test_suite/conductive_flame/src/run_star_extras.f90:152-182`.
struct ConstantSurfacePt {
    ln_t: f64,
    ln_p: f64,
}

impl crate::state::aux_hooks::OtherSurfacePtHook for ConstantSurfacePt {
    fn eval(
        &self,
        _model: &crate::state::model::StarModel,
        skip_partials: bool,
    ) -> Result<crate::state::model::SurfPt, StarError> {
        assert!(!skip_partials, "the equations pass skip_partials = false");
        Ok(crate::state::model::SurfPt {
            ln_t: self.ln_t,
            ln_p: self.ln_p,
            ..crate::state::model::SurfPt::default()
        })
    }
}

#[test]
fn eval_surf_bc_with_other_surface_pt_hook_uses_the_hook_values_exactly() {
    let mut model = load_1m_zams_with_hydro();
    let atm = model.surf_pt;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_surface_pt = true;
    }).unwrap();
    model.aux.other_surface_pt = Some(
        crate::state::aux_hooks::OtherSurfacePtHandle::new(ConstantSurfacePt {
            ln_t: 9.5,
            ln_p: 40.25,
        }),
    );
    eval_surf_bc(&mut model).expect("hook path");
    assert_eq!(
        model.surf_pt,
        crate::state::model::SurfPt {
            ln_t: 9.5,
            ln_p: 40.25,
            ..crate::state::model::SurfPt::default()
        }
    );
    assert_ne!(model.surf_pt, atm, "the atmosphere result is replaced");
    assert_eq!(model.ln_t_surf_ad.val.to_bits(), 9.5_f64.to_bits());
    assert_eq!(model.ln_peos_surf_ad.val.to_bits(), 40.25_f64.to_bits());
    assert_eq!(model.t_surf.to_bits(), spyres_math::exp(9.5).to_bits());
    assert_eq!(model.p_surf.to_bits(), spyres_math::exp(40.25).to_bits());
}

#[test]
fn test_eval_surf_bc_errors_loudly_on_use_other_surface_pt_without_hook() {
    let mut model = load_1m_zams_with_hydro();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_surface_pt = true;
    }).unwrap();
    let err = eval_surf_bc(&mut model)
        .expect_err("use_other_surface_pt without a hook must error");
    assert!(matches!(err, StarError::InvalidInput(_)), "got {err}");
    assert!(err.to_string().contains("use_other_surface_PT"), "{err}");

    // `RSP_flag` returns before `use_other_surface_PT`
    // (`hydro_vars.f90:421-435`).
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp_flag = true;
    }).unwrap();
    eval_surf_bc(&mut model).expect("RSP_flag precedes use_other_surface_pt");
}

/// `set_hydro_vars` never calls `get_surf_PT`; `PT_eqns_surf` does, on
/// every evaluation of the equations (`star/private/hydro_eqns.f90:770,
/// 838`). So `set_vars` leaves `Teff` and the surface P/T alone, and the
/// assembly's surface BC uses the cell-1 opacity as it is at assembly,
/// including a change made after the last `set_vars`.
#[test]
fn set_vars_leaves_surface_bc_and_assembly_reads_opacity_changed_after_it() {
    let mut model = load_1m_zams_with_hydro();
    model.dt = 1.0;
    assert_eq!(model.controls.atm_t_tau_opacity, AtmTTauOpacity::Fixed);
    model.save_start_values().expect("save_start_values");
    crate::evolve::support::record_start_of_step_energy_integrals(&mut model);

    let sentinel = crate::state::model::SurfPt {
        ln_t: -3.0,
        ln_p: -5.0,
        ..crate::state::model::SurfPt::default()
    };
    model.teff = -1.0;
    model.surf_pt = sentinel;
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    assert_eq!(model.teff.to_bits(), (-1.0_f64).to_bits());
    assert_eq!(model.surf_pt, sentinel);

    // As `adjust_model` changes `xa` after `set_vars`
    // (`star/private/relax.f90:4064-4066`), here its opacity.
    let mut stale = model.clone();
    eval_surf_bc(&mut stale).expect("surface BC before the change");
    model.opacity[0] *= 1.25;
    let mut expected = model.clone();
    eval_surf_bc(&mut expected).expect("surface BC after the change");
    assert_ne!(
        expected.surf_pt.ln_p.to_bits(),
        stale.surf_pt.ln_p.to_bits()
    );

    let mut sys = crate::hydro::eqns::HenyeySystem::new(0, 0, Vec::new());
    crate::hydro::eqns::assemble_henyey_system(&mut model, false, &mut sys)
        .expect("assembly");
    assert_eq!(model.surf_pt, expected.surf_pt);
    assert_eq!(model.teff.to_bits(), expected.teff.to_bits());
    assert!(model.teff > 0.0);
}

/// `PT_eqns_surf` runs after the cell equations and only when all of them
/// succeeded (`star/private/hydro_eqns.f90:279-285`): a failing cell
/// equation returns its own error, and the atmosphere does not run, so
/// `tau_base`, `tau_factor`, `Teff` and the surface P/T keep their values.
#[test]
fn failing_cell_equation_returns_its_error_before_the_atmosphere_runs() {
    let mut model = load_1m_zams_with_hydro();
    model.dt = 1.0;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.atm_option = AtmOption::IrradiatedGrey;
        ctl_mut.atm_irradiated_opacity = AtmIrradiatedOpacity::Fixed;
        ctl_mut.atm_irradiated_t_eq = 1000.0;
        ctl_mut.atm_irradiated_kap_v = 4.0e-3;
        ctl_mut.atm_irradiated_kap_v_div_kap_th = 0.0;
        ctl_mut.atm_irradiated_p_surf = 1.0e6;
        ctl_mut.atm_irradiated_errtol = 1.0e-9;
        ctl_mut.atm_irradiated_max_iters = 50;
    }).unwrap();
    model.save_start_values().expect("save_start_values");
    crate::evolve::support::record_start_of_step_energy_integrals(&mut model);
    let sentinel = crate::state::model::SurfPt {
        ln_t: -3.0,
        ln_p: -5.0,
        ..crate::state::model::SurfPt::default()
    };
    model.tau_base = 10.0;
    model.teff = -1.0;
    model.surf_pt = sentinel;
    let tau_factor = model.controls.tau_factor;
    let nz = model.nz;
    let dm_center = model.dm[nz - 1];
    // `rp13 + dr3 <= 0` in the innermost density equation.
    model.dm[nz - 1] = -dm_center;

    let mut sys = crate::hydro::eqns::HenyeySystem::new(0, 0, Vec::new());
    let err =
        crate::hydro::eqns::assemble_henyey_system(&mut model, false, &mut sys)
            .expect_err("the innermost density equation fails");
    assert!(
        err.to_string()
            .contains(&format!("non-positive inner volume at zone {}", nz - 1)),
        "{err}"
    );
    assert_eq!(model.tau_base.to_bits(), 10.0_f64.to_bits());
    assert_eq!(model.controls.tau_factor.to_bits(), tau_factor.to_bits());
    assert_eq!(model.teff.to_bits(), (-1.0_f64).to_bits());
    assert_eq!(model.surf_pt, sentinel);

    // With the cell equations passing, the same assembly runs the
    // atmosphere, which resets `tau_base` (`atm_support.f90:201-204`).
    model.dm[nz - 1] = dm_center;
    crate::hydro::eqns::assemble_henyey_system(&mut model, false, &mut sys)
        .expect("assembly");
    assert_eq!(model.tau_base.to_bits(), (2.0_f64 / 3.0).to_bits());
    assert_ne!(model.surf_pt, sentinel);
    assert!(model.teff > 0.0);
}

/// The atmosphere's density guess takes the cell value `s% abar(1)`
/// (`star/private/atm_support.f90:1211-1213`), while its opacity takes
/// the `zbar` of the current `xa(:,1)`, which `kap_get` recomputes
/// (`kap/public/kap_lib.f90:207-209`) whatever `s% zbar(1)` is: with
/// `xa` unchanged, changing the cell `abar` changes the iterated `T_tau`
/// surface P/T and changing the cell `zbar` does not.
#[test]
fn iterated_t_tau_atmosphere_reads_cell_abar_and_current_xa_zbar() {
    let mut model = load_1m_zams_with_hydro();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.atm_option = AtmOption::TTau;
        ctl_mut.atm_t_tau_opacity = AtmTTauOpacity::Iterated;
    }).unwrap();
    let mut base = model.clone();
    eval_surf_bc(&mut base).expect("cell abar, zbar");

    let mut zbar_changed = model.clone();
    zbar_changed.zbar[0] *= 1.5;
    eval_surf_bc(&mut zbar_changed).expect("changed cell zbar");
    assert_eq!(zbar_changed.surf_pt, base.surf_pt);

    model.abar[0] *= 1.5;
    eval_surf_bc(&mut model).expect("changed cell abar");
    assert_ne!(model.surf_pt, base.surf_pt);
}

/// An `other_kap_get` hook that returns `kap_get` scaled by `factor` and
/// records the zone index `k` of each call.
struct ScaledKap {
    factor: f64,
    ks: std::sync::Mutex<Vec<usize>>,
}

impl crate::micro::other_hooks::OtherKapGetHook for ScaledKap {
    fn other_kap_get(
        &self,
        args: &crate::micro::other_hooks::OtherKapGetArgs<'_>,
    ) -> Result<crate::micro::other_hooks::OtherKapGetResult, StarError> {
        self.ks.lock().expect("ks").push(args.k);
        let mut out = args.kap_get()?;
        out.kap *= self.factor;
        Ok(out)
    }
}

fn install_scaled_kap(
    model: &mut StarModel,
    factor: f64,
) -> std::sync::Arc<ScaledKap> {
    let hook = std::sync::Arc::new(ScaledKap {
        factor,
        ks: std::sync::Mutex::new(Vec::new()),
    });
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_kap = true;
    }).unwrap();
    model.aux.other_kap_get =
        Some(crate::micro::other_hooks::OtherKapGetHandle(hook.clone()));
    hook
}

fn set_irradiated_iterated(model: &mut StarModel) {
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.atm_option = AtmOption::IrradiatedGrey;
        ctl_mut.atm_irradiated_opacity = AtmIrradiatedOpacity::Iterated;
        ctl_mut.atm_irradiated_p_surf = 1.0e6;
        ctl_mut.atm_irradiated_t_eq = 1000.0;
        ctl_mut.atm_irradiated_kap_v = 1.0e-2;
        ctl_mut.atm_irradiated_kap_v_div_kap_th = 0.0;
        ctl_mut.atm_irradiated_max_iters = 50;
        ctl_mut.atm_irradiated_errtol = 1.0e-4;
    }).unwrap();
}

/// `use_other_kap` with no hook calls upstream's `null_other_kap_get`,
/// which fails (`star/other/other_kap.f90:70-71`), on every atmosphere
/// path that evaluates the opacity; `use_simple_es_for_kap` comes first
/// (`star/private/kap_support.f90:302-307`) and `fixed` never calls
/// `kap_proc`.
#[test]
fn test_atm_kap_proc_without_other_kap_hook_fails_as_upstream_null_hook() {
    let mut model = load_1m_zams_with_hydro();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_kap = true;
    }).unwrap();
    model.aux.other_kap_get = None;
    for opacity in [AtmTTauOpacity::Iterated, AtmTTauOpacity::Varying] {
        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.atm_option = AtmOption::TTau;
            ctl_mut.atm_t_tau_opacity = opacity;
        }).unwrap();
        let err = eval_surf_bc(&mut model).expect_err("null other_kap_get");
        assert!(matches!(err, StarError::MicrophysicsError(_)), "got {err}");
        assert!(err.to_string().contains("other_kap.f90:70-71"), "{err}");
    }
    set_irradiated_iterated(&mut model);
    let err = eval_surf_bc(&mut model).expect_err("null other_kap_get");
    assert!(err.to_string().contains("other_kap.f90:70-71"), "{err}");

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.atm_option = AtmOption::TTau;
        ctl_mut.atm_t_tau_opacity = AtmTTauOpacity::Iterated;
        ctl_mut.use_simple_es_for_kap = true;
    }).unwrap();
    eval_surf_bc(&mut model)
        .expect("use_simple_es_for_kap precedes use_other_kap");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_simple_es_for_kap = false;
        ctl_mut.atm_t_tau_opacity = AtmTTauOpacity::Fixed;
    }).unwrap();
    eval_surf_bc(&mut model).expect("T_tau fixed skips atm_kap_proc");
}

/// With an `other_kap_get` hook installed, `kap_proc` calls it with `k = 0`
/// in place of `kap_get` (`star/private/atm_support.f90:1262-1266`,
/// `star/private/kap_support.f90:481-487`): a hook returning `kap_get`
/// reproduces the standard atmosphere bit for bit, and a hook that scales
/// the opacity changes it.
#[test]
fn test_atm_kap_proc_calls_other_kap_hook_with_k_zero() {
    for setup in 0..3 {
        let mut base = load_1m_zams_with_hydro();
        match setup {
            0 => {
                base.override_controls_with("test", "test setup", |ctl_mut| {
                    ctl_mut.atm_option = AtmOption::TTau;
                    ctl_mut.atm_t_tau_opacity = AtmTTauOpacity::Iterated;
                }).unwrap();
            }
            1 => {
                base.override_controls_with("test", "test setup", |ctl_mut| {
                    ctl_mut.atm_option = AtmOption::TTau;
                    ctl_mut.atm_t_tau_opacity = AtmTTauOpacity::Varying;
                }).unwrap();
            }
            _ => set_irradiated_iterated(&mut base),
        }
        let mut plain = base.clone();
        eval_surf_bc(&mut plain).expect("kap_get");

        let mut same = base.clone();
        let hook = install_scaled_kap(&mut same, 1.0);
        eval_surf_bc(&mut same).expect("identity hook");
        assert_eq!(same.surf_pt, plain.surf_pt, "setup {setup}");
        let ks = hook.ks.lock().expect("ks").clone();
        assert!(!ks.is_empty(), "setup {setup}: hook not called");
        assert!(ks.iter().all(|&k| k == 0), "setup {setup}: {ks:?}");

        let mut scaled = base.clone();
        install_scaled_kap(&mut scaled, 3.0);
        eval_surf_bc(&mut scaled).expect("scaled hook");
        assert_ne!(scaled.surf_pt, plain.surf_pt, "setup {setup}");
    }
}

/// `kap_proc` returns `get_kap` unchanged: `opacity_factor`, `opacity_max`
/// and `opacity_min` scale and clip only the cell opacities in
/// `do_kap_for_cell` (`star/private/micro.f90:622-652`), so with the cell
/// opacities held fixed the atmosphere is unchanged.
#[test]
fn test_atm_kap_proc_ignores_cell_opacity_factor_and_limits() {
    for setup in 0..3 {
        let mut base = load_1m_zams_with_hydro();
        match setup {
            0 => {
                base.override_controls_with("test", "test setup", |ctl_mut| {
                    ctl_mut.atm_option = AtmOption::TTau;
                    ctl_mut.atm_t_tau_opacity = AtmTTauOpacity::Iterated;
                }).unwrap();
            }
            1 => {
                base.override_controls_with("test", "test setup", |ctl_mut| {
                    ctl_mut.atm_option = AtmOption::TTau;
                    ctl_mut.atm_t_tau_opacity = AtmTTauOpacity::Varying;
                }).unwrap();
            }
            _ => set_irradiated_iterated(&mut base),
        }
        let mut plain = base.clone();
        eval_surf_bc(&mut plain).expect("plain");
        for (factor, kmax, kmin) in
            [(3.0, 0.0, 0.0), (1.0, 1.0e-3, 0.0), (1.0, 0.0, 1.0e3)]
        {
            let mut m = base.clone();
            m.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.opacity_factor = factor;
                ctl_mut.opacity_max = kmax;
                ctl_mut.opacity_min = kmin;
            }).unwrap();
            eval_surf_bc(&mut m).expect("changed controls");
            assert_eq!(
                m.surf_pt, plain.surf_pt,
                "setup {setup}, {factor} {kmax} {kmin}"
            );
        }
    }
}

#[test]
fn test_eval_surf_bc_refreshes_photosphere_after_surface_pt_for_tau_below_one()
{
    // `star/private/hydro_vars.f90:464-467`: both `get_surf_PT` and
    // `other_surface_PT` call `set_phot_info` after updating `T_surf`.
    let mut model = load_1m_zams_with_hydro();
    let dtau0 = model.dm[0] * model.opacity[0]
        / (spyres_const::FOUR_PI * model.rmid[0] * model.rmid[0]);
    let tau_factor = 1.0 - (0.5 * dtau0 / model.tau_base.max(1.0e-30)).min(0.5);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.tau_factor = tau_factor;
    }).unwrap();
    model.t_surf = 2.0;
    model.ln_t_surf_ad = crate::StarAdOrder1::constant(spyres_math::log(2.0));
    crate::io::report::set_phot_info(&mut model);
    let stale_atm = crate::io::report::cached_photosphere_info(&model)
        .expect("stale photosphere");
    assert_eq!(stale_atm.cell_k_1based, 1);

    eval_surf_bc(&mut model).expect("get_surf_pt refresh");
    let after_atm = crate::io::report::cached_photosphere_info(&model)
        .expect("refreshed atm photosphere");
    let live_atm = crate::io::report::eval_photosphere_info(&model);
    assert_eq!(after_atm.cell_k_1based, 1);
    assert_ne!(after_atm.t_phot.to_bits(), stale_atm.t_phot.to_bits());
    assert_eq!(after_atm.t_phot.to_bits(), live_atm.t_phot.to_bits());
    assert_eq!(
        model.t_surf.to_bits(),
        spyres_math::exp(model.surf_pt.ln_t).to_bits()
    );
    assert_eq!(
        model.p_surf.to_bits(),
        spyres_math::exp(model.surf_pt.ln_p).to_bits()
    );

    let mut other_model = load_1m_zams_with_hydro();
    other_model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.tau_factor = tau_factor;
        ctl_mut.use_other_surface_pt = true;
    }).unwrap();
    other_model.aux.other_surface_pt = Some(
        crate::state::aux_hooks::OtherSurfacePtHandle::new(ConstantSurfacePt {
            ln_t: 9.5,
            ln_p: 40.25,
        }),
    );
    other_model.t_surf = 2.0;
    other_model.ln_t_surf_ad =
        crate::StarAdOrder1::constant(spyres_math::log(2.0));
    crate::io::report::set_phot_info(&mut other_model);
    let stale_other = crate::io::report::cached_photosphere_info(&other_model)
        .expect("stale other photosphere");
    assert_eq!(stale_other.cell_k_1based, 1);

    eval_surf_bc(&mut other_model).expect("other_surface_PT refresh");
    let after_other = crate::io::report::cached_photosphere_info(&other_model)
        .expect("refreshed other photosphere");
    let live_other = crate::io::report::eval_photosphere_info(&other_model);
    assert_eq!(after_other.cell_k_1based, 1);
    assert_ne!(after_other.t_phot.to_bits(), stale_other.t_phot.to_bits());
    assert_eq!(after_other.t_phot.to_bits(), live_other.t_phot.to_bits());
    assert_eq!(
        other_model.t_surf.to_bits(),
        spyres_math::exp(9.5).to_bits()
    );
    assert_eq!(
        other_model.p_surf.to_bits(),
        spyres_math::exp(40.25).to_bits()
    );
}

#[test]
fn test_1848_t_surf_and_p_surf_init_zero_rsp_eval_surf_bc_and_eqns() {
    use crate::hydro::eqns::{compute_x_scale, do_surf_bc_eqns, HenyeySystem};
    use crate::io::history::MesaCellValue;
    use crate::io::profile::columns::parse_star_profile_columns;
    use crate::io::profile::eval::{eval_profile_scalar, ProfilePrefixCache};
    use crate::io::report::{
        eval_photosphere_info, safe_log10, StepReportContext,
    };

    // 1. Fresh `StarModel::new` initializes `t_surf = 0.0` and `p_surf = 0.0`
    //    (`star/private/init.f90:698-699`), so `logT_face` at `k == 0`
    //    evaluates `safe_log10(0.0)` and `tface_0` uses `0.0` before any
    //    surface evaluation.
    let mut model = StarModel::new(
        3,
        vec![1, 2],
        StarJobControls::default(),
        StarControls::default(),
    );
    assert_eq!(model.t_surf.to_bits(), 0.0_f64.to_bits());
    assert_eq!(model.p_surf.to_bits(), 0.0_f64.to_bits());

    model.mstar = spyres_const::M_SUN;
    model.xmstar = spyres_const::M_SUN;
    model.cgrav.fill(spyres_const::STANDARD_CGRAV);
    model.dq = vec![0.1, 0.4, 0.5];
    model.dm = model.dq.iter().map(|&dq| dq * model.xmstar).collect();
    model.q = vec![1.0, 0.9, 0.5];
    model.m = model.q.iter().map(|&q| q * model.xmstar).collect();
    model.r = vec![
        spyres_const::R_SUN,
        0.8 * spyres_const::R_SUN,
        0.4 * spyres_const::R_SUN,
    ];
    model.rmid = vec![
        0.9 * spyres_const::R_SUN,
        0.6 * spyres_const::R_SUN,
        0.2 * spyres_const::R_SUN,
    ];
    model.t = vec![5.0e3, 1.0e4, 2.0e4];
    model.ln_t = model.t.iter().map(|&t| spyres_math::log(t)).collect();
    model.peos = vec![1.0e4, 2.0e4, 4.0e4];
    model.ln_peos = model.peos.iter().map(|&p| spyres_math::log(p)).collect();
    model.rho.fill(1.0e-7);
    model.opacity.fill(1.0);
    model.lum.fill(spyres_const::L_SUN);
    model.csound.fill(1.0e6);
    model.xh_mass.fill(0.7);
    model.yhe_mass.fill(0.28);
    let dtau0 = model.dm[0] * model.opacity[0]
        / (spyres_const::FOUR_PI * model.rmid[0] * model.rmid[0]);
    model.tau_base = 0.5 * dtau0;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.tau_factor = 0.5;
    }).unwrap();

    let specs = parse_star_profile_columns("logT_face\n", None)
        .expect("parse logT_face");
    let ctx = StepReportContext::compute_checked(&model).expect("ctx");
    let pfx =
        ProfilePrefixCache::build(&model, &ctx, &specs).expect("prefixes");
    let logt_face = eval_profile_scalar("logT_face", &model, &ctx, &pfx, 0)
        .expect("logT_face k=0");
    match logt_face {
        MesaCellValue::Float(v) => {
            assert_eq!(v.to_bits(), safe_log10(0.0).to_bits());
        }
        other @ MesaCellValue::Int(_) => panic!("unexpected int: {other:?}"),
    }

    let phot = eval_photosphere_info(&model);
    let tau00 = model.controls.tau_factor * model.tau_base;
    let tface_1 = 0.5 * (model.t[0] + model.t[1]);
    let want_tphot =
        0.0 + (tface_1 - 0.0) * (model.tau_base - tau00) / dtau0;
    assert_eq!(phot.t_phot.to_bits(), want_tphot.to_bits());

    // 2. With `RSP_flag = true`, `eval_surf_bc` sets `t_surf = T(1)` and
    //    `p_surf = Peos(1)` (`hydro_vars.f90:415-416, 421-433`).
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp_flag = true;
    }).unwrap();
    eval_surf_bc(&mut model).expect("rsp eval_surf_bc");
    assert_eq!(model.t_surf.to_bits(), model.t[0].to_bits());
    assert_eq!(model.p_surf.to_bits(), model.peos[0].to_bits());

    // 3. `do_surf_bc_eqns` (`PT_eqns_surf`, `hydro_eqns.f90:854-855`) updates
    //    `t_surf` and `p_surf` from `surf_pt`.
    let mut zams = load_1m_zams_with_hydro();
    set_hydro_vars(&mut zams, false, false).expect("zams hydro");
    eval_surf_bc(&mut zams).expect("zams eval_surf_bc");
    let expected_t = spyres_math::exp(zams.surf_pt.ln_t);
    let expected_p = spyres_math::exp(zams.surf_pt.ln_p);
    assert_eq!(zams.t_surf.to_bits(), expected_t.to_bits());
    assert_eq!(zams.p_surf.to_bits(), expected_p.to_bits());

    zams.t_surf = 0.0;
    zams.p_surf = 0.0;
    let x_scale = compute_x_scale(&zams, false);
    let mut sys = HenyeySystem::new(zams.nz, zams.layout.nvar_hydro, x_scale);
    do_surf_bc_eqns(&mut zams, &mut sys).expect("do_surf_bc_eqns");
    assert_eq!(zams.t_surf.to_bits(), expected_t.to_bits());
    assert_eq!(zams.p_surf.to_bits(), expected_p.to_bits());
}

#[test]
fn test_685_do_brunt_b_evaluates_uniform_faces_checks_logrho_and_preserves_comp_term(
) {
    let mut model = load_1m_zams_with_hydro();
    let nz = model.nz;
    let nc = model.species;
    let k_mid = nz / 2;

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.calculate_brunt_b = true;
        ctl_mut.calculate_brunt_n2 = true;
        ctl_mut.use_mass_corrections = false;
        ctl_mut.mix_wind.num_cells_for_smooth_brunt_b = 0;
    }).unwrap();

    // Make composition strictly uniform across all cells so `xa_00 == xa_m1`
    // at every interior face.
    let cell0 = model.xa[..nc].to_vec();
    for k in 1..nz {
        model.xa[k * nc..(k + 1) * nc].copy_from_slice(&cell0);
    }

    // 1. `do_brunt_b` must leave `brunt_n2_composition_term` untouched (`brunt.f90:53-81`)
    //    and populate both `brunt_b` and `unsmoothed_brunt_b` from the real EOS difference.
    let sentinel = 7.75;
    model.aux.brunt_n2_composition_term[k_mid] = sentinel;
    model.brunt_b.fill(99.0);
    model.aux.mixing.unsmoothed_brunt_b.fill(99.0);
    crate::hydro::vars::do_brunt_b(&mut model)
        .expect("uniform do_brunt_b succeeds");
    assert_eq!(
        model.aux.brunt_n2_composition_term[k_mid], sentinel,
        "do_brunt_b must not clear or overwrite brunt_n2_composition_term"
    );
    for k in 0..nz {
        // `brunt.f90:306`: `(lnP1 - lnP2) / delta_lnP / chiT_face` divides `+0.0`
        // by negative `delta_lnP` on interior faces `k >= 1`, yielding `-0.0`.
        let want_bits = if k == 0 {
            0.0_f64.to_bits()
        } else {
            (-0.0_f64).to_bits()
        };
        assert_eq!(
            model.aux.mixing.unsmoothed_brunt_b[k].to_bits(),
            want_bits,
            "uniform xa without mass corrections must yield zero brunt_B at face {k}"
        );
        assert_eq!(
            model.brunt_b[k].to_bits(),
            model.aux.mixing.unsmoothed_brunt_b[k].to_bits(),
            "num_cells_for_smooth_brunt_b=0 must preserve unsmoothed_brunt_b at face {k}"
        );
    }

    // 2. Removed `xa_00 == xa_m1` short-circuit: EOS cutoff `logRho < -25`
    //    must fail even on a uniform-composition face (`brunt.f90:282-296`).
    let mut low_rho = model.clone();
    let sentinel_unsmoothed = -123.45;
    low_rho.aux.mixing.unsmoothed_brunt_b[nz - 1] = sentinel_unsmoothed;
    let bad_lnd = -26.0 * spyres_const::LN10;
    let bad_rho = spyres_math::exp(bad_lnd);
    low_rho.lnd[k_mid - 1] = bad_lnd;
    low_rho.lnd[k_mid] = bad_lnd;
    low_rho.rho[k_mid - 1] = bad_rho;
    low_rho.rho[k_mid] = bad_rho;
    let err = crate::hydro::vars::do_brunt_b(&mut low_rho)
        .expect_err("uniform face with logRho < -25 must fail in get_eos");
    assert!(
        err.to_string().contains("logRho")
            || err.to_string().contains("get_eos"),
        "unexpected error: {err}"
    );
    // `unsmoothed_brunt_b` must only be saved after the loop succeeds (`brunt.f90:75-81`).
    assert_eq!(
        low_rho.aux.mixing.unsmoothed_brunt_b[nz - 1],
        sentinel_unsmoothed,
        "failing do_brunt_b must not overwrite unsmoothed_brunt_b"
    );

    // 3. `stop_for_bad_nums` triggers `fatal_bad_num_error` on non-finite `B` (`star/private/brunt.f90:327-330`).
    let mut bad_b = model.clone();
    bad_b.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.stop_for_bad_nums = true;
    }).unwrap();
    bad_b.chi_t[k_mid - 1] = 0.0;
    bad_b.chi_t[k_mid] = 0.0;
    let stop_err = crate::hydro::vars::do_brunt_b(&mut bad_b)
        .expect_err("stop_for_bad_nums must abort on non-finite brunt_B");
    assert!(
        matches!(stop_err, crate::StarError::InvalidInput(_))
            && stop_err.to_string().contains("do_brunt_B_MHM_form"),
        "expected fatal_bad_num_error, got: {stop_err}"
    );
}

#[test]
fn test_857_atm_eos_proc_passes_unclamped_density_guess() {
    let model = load_1m_zams_with_hydro();
    let ht = crate::micro::micro::builtin_helm_table().expect("helm table");
    let chem = crate::rsp::eos_kap::RspChemCache::from_model_zone0(&model)
        .expect("chem cache");

    // 1. Valid photosphere `(lnP, lnT)` succeeds cleanly.
    let ln_p_ok = model.ln_peos[0];
    let ln_t_ok = model.ln_t[0];
    let ok_res = crate::hydro::brunt_surf::atm_eos_proc(
        ht,
        &chem,
        &model.eos_config,
        ln_p_ok,
        ln_t_ok,
        "test_857_ok",
    )
    .expect("valid photosphere atm_eos_proc succeeds");
    assert!(ok_res.ln_rho.is_finite());

    // 2. Underflowed pressure `exp(ln_p) = 0.0` gives `rho_guess = 0.0`;
    //    without the non-upstream `1e-40` clamp (`atm_support.f90:1211-1219`),
    //    `log10(0.0) = -inf` reaches `eos_dt_get_rho` and returns `Err` cleanly.
    let err = crate::hydro::brunt_surf::atm_eos_proc(
        ht,
        &chem,
        &model.eos_config,
        -800.0,
        8.3,
        "test_857_underflow",
    )
    .expect_err("underflowed p = 0 must not clamp rho_guess to 1e-40");
    assert!(
        err.to_string().contains("rho=0e0")
            || err.to_string().contains("non-positive"),
        "unexpected error message: {err}"
    );
}

/// Sets `brunt_B(k) = k` and counts calls (an `other_brunt` /
/// `other_brunt_smoothing` stand-in installed by a case's extras).
struct CountingBrunt(std::sync::Arc<std::sync::atomic::AtomicUsize>);

impl crate::state::aux_hooks::StarModelHook for CountingBrunt {
    fn apply(
        &self,
        model: &mut crate::state::model::StarModel,
    ) -> Result<(), StarError> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        for (k, b) in model.brunt_b.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            {
                *b = k as f64;
            }
        }
        Ok(())
    }
}

#[test]
fn use_other_brunt_replaces_mhm_form_and_smoothing_hook_runs_after_smoothing() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    let mut model = load_1m_zams_with_hydro();
    let nz = model.nz;

    // Default `other_brunt` (`star/other/other_brunt.f90:30-39`) zeroes
    // `brunt_N2` and leaves `brunt_B`, which `do_brunt_B` then copies to
    // `unsmoothed_brunt_B` (`star/private/brunt.f90:59-81`).
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_brunt = true;
        ctl_mut.mix_wind.num_cells_for_smooth_brunt_b = 0;
    }).unwrap();
    model.brunt_b.fill(0.25);
    model.brunt_n2.fill(3.0);
    crate::hydro::vars::do_brunt_b(&mut model).expect("default other_brunt");
    assert!(model.brunt_n2[..nz].iter().all(|v| v.to_bits() == 0));
    assert!(model.aux.mixing.unsmoothed_brunt_b[..nz]
        .iter()
        .all(|v| v.to_bits() == 0.25f64.to_bits()));

    // A bad value left by `other_brunt` is a fatal `mesa_error` (`:77-80`).
    model.brunt_b[nz / 2] = f64::NAN;
    let err = crate::hydro::vars::do_brunt_b(&mut model)
        .expect_err("bad unsmoothed_brunt_B");
    assert!(
        matches!(err, StarError::InvalidInput(ref m) if m.contains("mesa_error"))
    );

    // Installed hooks: `other_brunt` sets the values and
    // `other_brunt_smoothing` runs once after `smooth_brunt_B` (`:83-92`).
    let calls = Arc::new(AtomicUsize::new(0));
    let smooth_calls = Arc::new(AtomicUsize::new(0));
    model.aux.other_brunt =
        Some(crate::state::aux_hooks::StarModelHookHandle::new(
            CountingBrunt(Arc::clone(&calls)),
        ));
    model.aux.other_brunt_smoothing =
        Some(crate::state::aux_hooks::StarModelHookHandle::new(
            CountingBrunt(Arc::clone(&smooth_calls)),
        ));
    crate::hydro::vars::do_brunt_b(&mut model).expect("custom other_brunt");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(smooth_calls.load(Ordering::SeqCst), 0);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_brunt_smoothing = true;
    }).unwrap();
    crate::hydro::vars::do_brunt_b(&mut model).expect("custom smoothing");
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(smooth_calls.load(Ordering::SeqCst), 1);
    #[allow(clippy::cast_precision_loss)]
    let last = (nz - 1) as f64;
    assert_eq!(
        model.aux.mixing.unsmoothed_brunt_b[nz - 1].to_bits(),
        last.to_bits()
    );
}
