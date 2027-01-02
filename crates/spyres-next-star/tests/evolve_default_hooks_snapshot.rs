// SPDX-License-Identifier: GPL-3.0-or-later
//! Regression snapshot (`#2225`): a plain `evolve` (no hooks) on the toy
//! ZAMS model gives the same history, every row and field, as before the
//! loop was shared with the relax phase (`evolve_core`). The hash was
//! taken on the lab head before that change; it is a regression snapshot
//! of this engine's own output, not a MESA reference.

use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::run::evolve;
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

/// FNV-1a over the rows' `Debug` text: Rust prints an `f64` in the
/// shortest form that reads back to the same bits, so equal text is equal
/// bits (signed zeros and NaN payloads apart).
fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[test]
fn a_plain_evolve_keeps_its_history_bits_through_the_shared_loop() {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.remesh = false;
    // The snapshot predates the `1 - zeta` identity (#2387); MESA's form
    // keeps the hash a check of the shared loop alone.
    cfg.conv.zeta_form = spyres_next_star::mlt::ZetaForm::Mesa;
    // It also predates the pass on every try as the default (`#2226`);
    // the swing trigger, the default then, keeps the hash.
    cfg.corrector = spyres_next_star::recipe::CorrectorPass::Triggered(
        spyres_next_star::recipe::PASS_TRIGGER_LAMBDA,
    );
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = 1e6 * YEAR;
    let out = evolve::<Exact>(&cfg, s, 0.0, 12, |_, _, _| {}).expect("evolve");
    // Everything but wall times and work counters.
    let mut text = format!(
        "{:?}\n{:?}\n{:?}\n{}\n",
        out.history, out.final_state, out.retries, out.stop
    );
    for r in &out.steps {
        text.push_str(&format!(
            "{} {:?} {:?} {:?} {:?} {:?}\n",
            r.model, r.dt, r.limiting, r.energy, r.total_energy, r.nuc_heating
        ));
    }
    // Columns added after the snapshot, zero here (no iron core): taken out
    // of the text, so that the old hash still covers every older field.
    let added = "fe_core_mass: 0.0, fe_core_infall: 0.0";
    assert_eq!(text.matches(added).count(), out.history.len());
    let mut text = text.replace(&format!(", {added}"), "");
    // The neutrino luminosity, added later: each row's own value is taken
    // out once, wherever it stands in the row.
    for r in &out.history {
        let lneu = format!(", log_lneu: {:?}", r.log_lneu);
        assert!(r.log_lneu.is_finite() && text.contains(&lneu), "{lneu}");
        text = text.replacen(&lneu, "", 1);
    }
    assert!(!text.contains("log_lneu"));
    // End-of-step log_Lnuc (`#2496`, output only, added column): equal to
    // `log_lnuc` without `op_split_burn`, taken out once per row so the old
    // hash still covers every older field.
    for r in &out.history {
        assert_eq!(r.log_lnuc_end_of_step.to_bits(), r.log_lnuc.to_bits());
        let eos_lnuc =
            format!(", log_lnuc_end_of_step: {:?}", r.log_lnuc_end_of_step);
        assert!(text.contains(&eos_lnuc), "{eos_lnuc}");
        text = text.replacen(&eos_lnuc, "", 1);
    }
    assert!(!text.contains("log_lnuc_end_of_step"));
    // The central Ye, added later, taken out the same way.
    for r in &out.history {
        let ye = format!(", center_ye: {:?}", r.center_ye);
        assert!(r.center_ye > 0.0 && text.contains(&ye), "{ye}");
        text = text.replacen(&ye, "", 1);
    }
    assert!(!text.contains("center_ye"));
    // The helium core mass, added later, taken out the same way.
    for r in &out.history {
        let he = format!(", he_core_mass: {:?}", r.he_core_mass);
        assert!(text.contains(&he), "{he}");
        text = text.replacen(&he, "", 1);
    }
    assert!(!text.contains("he_core_mass"));
    // Each row's step length, added later, taken out the same way (the
    // rows come first in the text, before the final state's own `dt`).
    for r in &out.history {
        let dt = format!(", dt: {:?}, num_zones: ", r.dt);
        assert!(r.dt > 0.0 && text.contains(&dt), "{dt}");
        text = text.replacen(&dt, ", num_zones: ", 1);
    }
    // Cell velocities (`u_flag`), added later and `None` on this plain run:
    // taken out once from `final_state` so the old hash still covers every
    // older field.
    assert!(out.final_state.u.is_none());
    let u_none = ", u: None";
    assert_eq!(text.matches(u_none).count(), 1);
    let text = text.replacen(u_none, "", 1);
    // Surface `omega/omega_crit`, added later (`None` on a non-rotating run):
    // taken out once per history row so the old hash still covers every older
    // field.
    let w_none = ", surf_avg_omega_div_omega_crit: None";
    assert_eq!(text.matches(w_none).count(), out.history.len());
    let text = text.replace(w_none, "");
    // `M_below_vesc`, added later (`None` without cell-centred `u`):
    // taken out once per history row so the old hash still covers every older
    // field.
    let v_none = ", m_below_vesc: None";
    assert_eq!(text.matches(v_none).count(), out.history.len());
    let mut text = text.replace(v_none, "");
    // Output-only history columns added later (`p9b`): each row's exact
    // field text is taken out once so the old hash still covers every older
    // field bit-for-bit.
    for r in &out.history {
        for (label, frag) in [
            (
                "star_age_sec",
                format!(", star_age_sec: {:?}", r.star_age_sec),
            ),
            (
                "co_core_mass",
                format!(", co_core_mass: {:?}", r.co_core_mass),
            ),
            (
                "neutron_rich_core_mass",
                format!(
                    ", neutron_rich_core_mass: {:?}",
                    r.neutron_rich_core_mass
                ),
            ),
            ("center_c12", format!(", center_c12: {:?}", r.center_c12)),
            ("center_n14", format!(", center_n14: {:?}", r.center_n14)),
            ("center_o16", format!(", center_o16: {:?}", r.center_o16)),
            ("surface_c12", format!(", surface_c12: {:?}", r.surface_c12)),
            ("surface_o16", format!(", surface_o16: {:?}", r.surface_o16)),
            (
                "center_entropy",
                format!(", center_entropy: {:?}", r.center_entropy),
            ),
            (
                "surf_avg_v_rot",
                format!(", surf_avg_v_rot: {:?}", r.surf_avg_v_rot),
            ),
            ("grav_dark", format!(", grav_dark: {:?}", r.grav_dark)),
            (
                "total_energy",
                format!(", total_energy: {:?}", r.total_energy),
            ),
            (
                "total_radial_kinetic_energy",
                format!(
                    ", total_radial_kinetic_energy: {:?}",
                    r.total_radial_kinetic_energy
                ),
            ),
            (
                "rel_run_e_err",
                format!(", rel_run_e_err: {:?}", r.rel_run_e_err),
            ),
            ("t_ejecta", format!(", t_ejecta: {:?}", r.t_ejecta)),
            (
                "m_infall_1e8",
                format!(", m_infall_1e8: {:?}", r.m_infall_1e8),
            ),
        ] {
            assert!(text.contains(&frag), "missing {label}: {frag}");
            text = text.replacen(&frag, "", 1);
        }
    }
    assert!(out.history.iter().all(|r| r.surf_avg_v_rot.is_none()
        && r.grav_dark.is_none()
        && r.total_radial_kinetic_energy.is_none()
        && r.t_ejecta.is_none()
        && r.m_infall_1e8.is_none()));
    eprintln!(
        "snapshot hash {:#018x} over {} bytes, {} steps, stop {}",
        fnv(&text),
        text.len(),
        out.steps.len(),
        out.stop
    );
    assert_eq!(out.steps.len(), 12, "{}", out.stop);
    assert_eq!(fnv(&text), SNAPSHOT);
}

/// Updated after `#2459` time-centred thermal neutrino losses
/// (`0x4c3d_cebe_49dc_a925` after the composition step of the mixing enthalpy
/// at a face went from `1e-5` to `1e-4` in `#2461`, `0x2bc1_87aa_945f_e308`
/// with `1e-5`, `0x55d6_81c7_0430_b444` (enthalpy spread over cells),
/// `0xdc31_4b77_0ab7_711b` (`dlnR`, cancellation-free `volume_row`) and
/// `0x59d2_7be7_622f_0146`).
const SNAPSHOT: u64 = 0x83ff_03b0_4d6a_c430;
