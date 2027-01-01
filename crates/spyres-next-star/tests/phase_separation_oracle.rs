// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle for phase separation on crystallisation (`#2225`): this crate's
//! operator ([`PhaseSeparation`]) against the frozen engine's
//! transcription (`spyres_star::do_phase_separation_step`,
//! `star/private/phase_separation.f90`).
//!
//! The state is MESA `26.4.1`'s own last model of `wd_cool_0.6M`
//! (`final.mod` of the stored reference run), whose core MESA crystallised
//! and separated out to `0.579 Msun`. The crystal core's boundary is set
//! back inside the solid, so that both engines move every cell between it
//! and the liquid again, each followed by its outward mixing. Both read
//! the frozen `Skye` phase (the operator is given the run's EOS in
//! [`SkyePhaseMode::Standard`] with PC's rule for solid mixtures), so the
//! operator is the only difference apart from the density search: MESA
//! stops at `1e-8` in `log rho` (`micro.f90:310-311`), this crate at
//! round-off. Cell masses `m` differ in their last bits (this crate sums
//! the cells' masses, MESA carries `q`), so the boundary and mixing masses
//! are compared as the cell they name.

use std::path::PathBuf;

use spyres_eos::SkyeSolidMixingRule;
use spyres_next_eos::SkyePhaseMode;
use spyres_next_num::Exact;
use spyres_next_star::consts::M_SUN;
use spyres_next_star::init_mod::{load_mod_file, StartOverrides};
use spyres_next_star::phase_separation::{
    blouin_delta_xne, blouin_delta_xo, Diagram, PhaseSeparation,
    PhaseSeparationSettings,
};
use spyres_next_star::recipe::SkyeSolidMixingRule as Rule;
use spyres_next_star::run::Micro;
use spyres_next_star::species::Species;
use spyres_next_star::StarConfig;
use spyres_star::io::model_io::do_read_saved_model;
use spyres_star::{
    do_phase_separation_step, set_hydro_vars, StarControls, StarJobControls,
};

const NET: &str = "co_burn_extras.net";
const ZBASE: f64 = 0.02;
/// The step the energy is divided by (s): 1e8 yr.
const DT: f64 = 1e8 * 3.155_692_597_47e7;

fn require_zero_skips() -> bool {
    !std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0")
}

fn final_mod() -> Option<PathBuf> {
    let p = std::env::var_os("SPYRES_MESA_RUNS")
        .map(|d| PathBuf::from(d).join("star/wd_cool_0.6M/final.mod"))
        .filter(|p| p.is_file());
    if p.is_none() {
        assert!(
            !require_zero_skips(),
            "SPYRES_MESA_RUNS unset: set it to the stored MESA 26.4.1 runs, \
             or SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
        );
        eprintln!("SKIPPED: SPYRES_MESA_RUNS unset");
    }
    p
}

#[test]
fn the_blouin_fits_are_the_frozen_engines_bit_for_bit() {
    for i in 0..=1000 {
        let x = f64::from(i) / 1000.0;
        assert_eq!(
            blouin_delta_xo(x).to_bits(),
            spyres_star::blouin_delta_xo(x).to_bits(),
            "C/O at {x}"
        );
        assert_eq!(
            blouin_delta_xne(x).to_bits(),
            spyres_star::blouin_delta_xne(x).to_bits(),
            "O/Ne at {x}"
        );
    }
}

/// Registered mark PS0. Both engines take the PC rule for solid mixtures:
/// for a charge ratio above 4 this crate no longer uses MESA's Ogata fit,
/// which divides by zero there (`#2465`), and this model holds such pairs.
/// With `'Ogata'` in both the energies are 1.14e-3 apart, with PC 3.1e-5.
#[test]
#[allow(clippy::too_many_lines)]
fn moving_the_solid_cells_of_mesas_last_wd_cool_model_again_matches_the_frozen_operator(
) {
    let Some(path) = final_mod() else { return };
    let boundary = 0.55 * M_SUN;

    // The frozen engine.
    let text = std::fs::read_to_string(&path).expect("read .mod");
    let sc = StarControls {
        zbase: ZBASE,
        ..StarControls::default()
    };
    let mut job = StarJobControls::default();
    NET.clone_into(&mut job.net_name);
    let mut fm =
        do_read_saved_model(&text, sc, job, path.parent()).expect("frozen");
    fm.override_eos_config_with("test:phase_separation_oracle", "case", |e| {
        e.skye.skye_solid_mixing_rule = SkyeSolidMixingRule::Pc;
    })
    .expect("eos");
    fm.override_kap_config_with("test:phase_separation_oracle", "case", |k| {
        k.use_type2_opacities = true;
    })
    .expect("kap");
    set_hydro_vars(&mut fm, false, false).expect("set_hydro_vars");
    fm.dt = DT;
    fm.aux.crystal_core_boundary_mass = boundary;
    let t0 = std::time::Instant::now();
    do_phase_separation_step(&mut fm, DT).expect("frozen phase separation");
    let frozen_wall = t0.elapsed().as_secs_f64();

    // This crate.
    let sp = Species::of_net_name(NET).expect("species");
    let loaded =
        load_mod_file(&path, &sp, &StartOverrides::default()).expect("load");
    let mut state = loaded.state;
    let mut cfg = StarConfig::new(NET, ZBASE, 1.8);
    cfg.kap.use_type2_opacities = true;
    cfg.skye_solid_mixing_rule = Rule::Pc;
    cfg.skye_phase_mode = SkyePhaseMode::Standard;
    let micro = Micro::new(&cfg).expect("microphysics");
    let (derived, _) = micro.evaluate(&state).expect("microphysics");
    let eos = micro.eos.fast().expect("fast EOS").clone();
    let names = sp.names();
    let at = |n: &str| names.iter().position(|s| s == n).expect(n);
    let settings = PhaseSeparationSettings {
        diagram: Diagram::Co,
        heating: true,
        use_brunt: true,
        min_dq: fm.controls.mix_wind.min_dq,
        mask_faces: false,
    };
    let mut ps = PhaseSeparation::new(
        settings,
        (at("c12"), at("o16")),
        eos,
        micro.kap.clone(),
        boundary,
    )
    .expect("operator");
    let x0 = state.x.clone();
    let t0 = std::time::Instant::now();
    let r = ps
        .run::<Exact>(&mut state, &derived, cfg.conv, DT)
        .expect("phase separation");
    let wall = t0.elapsed().as_secs_f64();

    let nz = state.n_zones();
    assert_eq!(fm.nz, nz);
    let ns = sp.n();
    let (mut worst, mut changed_ours, mut changed_frozen, mut differ) =
        (0.0_f64, 0, 0, 0);
    for k in 0..nz {
        let mut ch_o = false;
        let mut ch_f = false;
        for s in 0..ns {
            let o = state.x.get(s, k);
            let f = fm.xa[k * ns + s];
            let start = x0.get(s, k);
            ch_o |= o.to_bits() != start.to_bits();
            ch_f |= f.to_bits() != start.to_bits();
            worst = worst.max((o - f).abs());
        }
        changed_ours += usize::from(ch_o);
        changed_frozen += usize::from(ch_f);
        differ += usize::from(ch_o != ch_f);
    }
    let e_frozen: f64 = (0..nz)
        .map(|k| fm.aux.eps_phase_separation[k] * fm.dm[k] * DT)
        .sum();
    eprintln!(
        "moved {}, largest mixing {} cells; changed cells ours {changed_ours} \
         frozen {changed_frozen} ({differ} differ); worst |dX| {worst:e}",
        r.moved, r.mixed
    );
    eprintln!(
        "boundary ours {:.12} frozen {:.12} Msun; mixing mass ours {:.12} \
         frozen {:.12} Msun",
        r.boundary_mass / M_SUN,
        fm.aux.crystal_core_boundary_mass / M_SUN,
        ps.mixing_mass / M_SUN,
        fm.aux.phase_sep_mixing_mass / M_SUN
    );
    eprintln!(
        "energy ours {:e} frozen {e_frozen:e} erg (rel {:e})",
        r.energy,
        (r.energy - e_frozen) / e_frozen
    );
    eprintln!(
        "ours: {} solves, {} EOS, {} opacity calls, {wall:.2} s; MESA's \
         order: {} solves; frozen {frozen_wall:.2} s",
        r.solves, r.eos_calls, r.kap_calls, r.mesa_solves
    );
    assert!(r.moved > 10, "the test moves cells: {}", r.moved);
    assert_eq!(differ, 0, "the same cells change");
    // Both masses are a cell's `m`: the same cell in both engines. The
    // values differ in the last bits because this crate forms `m` from the
    // cells' masses, where MESA and the frozen engine carry `q` from the
    // `.mod`'s `dq` (as `fe_core_infall_oracle` notes): the boundary
    // measured 19 ULP apart. The comparison registered before the first
    // run asked for both masses bit for bit and failed there; with the
    // cause traced, the same cell and `1e-13` relative are the check.
    let m = spyres_next_star::rotation::enclosed_masses(&state);
    let cell_of =
        |v: f64, m: &[f64]| m.iter().position(|x| x.to_bits() == v.to_bits());
    let ours_b = cell_of(r.boundary_mass, &m).expect("ours: a cell's m");
    let frozen_b = cell_of(fm.aux.crystal_core_boundary_mass, &fm.m)
        .expect("frozen: a cell's m");
    assert_eq!(ours_b, frozen_b, "boundary cell");
    let ours_mix = cell_of(ps.mixing_mass, &m).expect("ours: a cell's m");
    let frozen_mix = cell_of(fm.aux.phase_sep_mixing_mass, &fm.m)
        .expect("frozen: a cell's m");
    assert_eq!(ours_mix, frozen_mix, "mixing mass cell");
    assert!(
        ((r.boundary_mass - fm.aux.crystal_core_boundary_mass)
            / fm.aux.crystal_core_boundary_mass)
            .abs()
            <= 1e-13,
        "boundary mass"
    );
    assert!(worst <= 1e-12, "worst |dX| {worst:e}");
    assert!(
        ((r.energy - e_frozen) / e_frozen).abs() <= 1e-3,
        "energy {:e} against {e_frozen:e}",
        r.energy
    );
}

/// Registered with NM1: the no-mixing mask after the same call names the
/// same faces as the frozen engine's rule (`turb_info.f90:143-159`,
/// `spyres_star` `do1_mlt_2`) read on its own state after its call.
#[test]
fn the_no_mixing_mask_after_moving_mesas_last_wd_cool_model_is_the_frozen_rules(
) {
    let Some(path) = final_mod() else { return };
    let boundary = 0.55 * M_SUN;

    let text = std::fs::read_to_string(&path).expect("read .mod");
    let sc = StarControls {
        zbase: ZBASE,
        ..StarControls::default()
    };
    let mut job = StarJobControls::default();
    NET.clone_into(&mut job.net_name);
    let mut fm =
        do_read_saved_model(&text, sc, job, path.parent()).expect("frozen");
    fm.override_eos_config_with("test:phase_separation_oracle", "case", |e| {
        e.skye.skye_solid_mixing_rule = SkyeSolidMixingRule::Ogata;
    })
    .expect("eos");
    fm.override_kap_config_with("test:phase_separation_oracle", "case", |k| {
        k.use_type2_opacities = true;
    })
    .expect("kap");
    set_hydro_vars(&mut fm, false, false).expect("set_hydro_vars");
    fm.dt = DT;
    fm.aux.crystal_core_boundary_mass = boundary;
    do_phase_separation_step(&mut fm, DT).expect("frozen phase separation");
    // The frozen rule (`spyres_star` `hydro/vars.rs`, `do1_mlt_2`).
    let pad = fm.controls.mix_wind.min_dq * fm.m[0] * 0.5;
    let frozen: Vec<i8> = (0..fm.nz)
        .map(|k| {
            let phase = fm.eos_res[k][spyres_eos::I_PHASE];
            if (phase > 0.5 && fm.mu[k] > 1.7)
                || fm.aux.crystal_core_boundary_mass + pad > fm.m[k]
            {
                -1
            } else if fm.m[k] <= fm.aux.phase_sep_mixing_mass {
                10
            } else {
                0
            }
        })
        .collect();

    let sp = Species::of_net_name(NET).expect("species");
    let loaded =
        load_mod_file(&path, &sp, &StartOverrides::default()).expect("load");
    let mut state = loaded.state;
    let mut cfg = StarConfig::new(NET, ZBASE, 1.8);
    cfg.kap.use_type2_opacities = true;
    cfg.skye_solid_mixing_rule = Rule::Ogata;
    cfg.skye_phase_mode = SkyePhaseMode::Standard;
    let micro = Micro::new(&cfg).expect("microphysics");
    let (derived, _) = micro.evaluate(&state).expect("microphysics");
    let eos = micro.eos.fast().expect("fast EOS").clone();
    let names = sp.names();
    let at = |n: &str| names.iter().position(|s| s == n).expect(n);
    let settings = PhaseSeparationSettings {
        diagram: Diagram::Co,
        heating: true,
        use_brunt: true,
        min_dq: fm.controls.mix_wind.min_dq,
        mask_faces: true,
    };
    let mut ps = PhaseSeparation::new(
        settings,
        (at("c12"), at("o16")),
        eos,
        micro.kap.clone(),
        boundary,
    )
    .expect("operator");
    let r = ps
        .run::<Exact>(&mut state, &derived, cfg.conv, DT)
        .expect("phase separation");
    let ours = ps.mask();
    let count = |m: &[i8], c: i8| m.iter().filter(|v| **v == c).count();
    eprintln!(
        "crystallized ours {} frozen {}; mixed region ours {} frozen {}; \
         {} EOS calls",
        count(ours, -1),
        count(&frozen, -1),
        count(ours, 10),
        count(&frozen, 10),
        r.eos_calls
    );
    assert_eq!(ours.len(), frozen.len());
    let differ: Vec<usize> = (0..frozen.len())
        .filter(|&k| ours[k] != frozen[k])
        .collect();
    assert!(differ.is_empty(), "faces that differ: {differ:?}");
    assert!(count(ours, -1) > 0 && count(ours, 10) > 0, "both rules act");
}
