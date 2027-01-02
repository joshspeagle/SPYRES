// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's `mass_conv_core` from the mixing table (`#2225`):
//! [`MixTable::cz_bdy_mass`] (`set_cz_bdy_mass`,
//! `star/private/mix_info.f90:472-515`) and [`MixTable::mass_conv_core`]
//! (`set_mass_conv_core`, `star/private/report.f90:456-475`), on hand
//! tables and against the inputs and history value of a real MESA
//! `26.4.1` step.

#![allow(clippy::float_cmp)]

use spyres_next_num::Exact;
use spyres_next_star::consts::M_SUN;
use spyres_next_star::consts::YEAR;
use spyres_next_star::mixinfo::MixTable;
use spyres_next_star::mlt::MixClass;
use spyres_next_star::physics::face_masses;
use spyres_next_star::run::{evolve, render_history, HistoryRow};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

const XMSTAR: f64 = 16.0 * M_SUN;

/// A table of `classes.len()` cells, surface first, with face `q`
/// falling linearly from 1 to `1 / nz` and the given `gradL - gradr`
/// at each face (`gradL = 0.4`).
fn table(classes: &[MixClass], gl_minus_gr: &[f64]) -> MixTable {
    let nz = classes.len();
    let q: Vec<f64> = (0..nz).map(|k| (nz - k) as f64 / nz as f64).collect();
    let dq: Vec<f64> = (0..nz).map(|_| 1.0 / nz as f64).collect();
    MixTable {
        class: classes.to_vec(),
        m: q.iter().map(|v| v * XMSTAR).collect(),
        q,
        dq,
        grad_l: vec![0.4; nz],
        gradr: gl_minus_gr.iter().map(|d| 0.4 - d).collect(),
        grada: vec![0.4; nz],
        cz_bdy_dq: vec![0.0; nz],
        m_center: 0.0,
        xmstar: XMSTAR,
        ..MixTable::default()
    }
}

use MixClass::{Convective as C, None as N};

#[test]
fn a_core_top_with_a_sign_change_sits_at_the_zero_of_gradl_minus_gradr() {
    // Faces 5 to 7 convect; gradL - gradr changes sign between faces 4
    // and 5, so the top lies inside cell 4.
    let gl = [0.3, 0.2, 0.1, 0.05, 0.02, -0.06, -0.1, -0.2];
    let mut t = table(&[N, N, N, N, N, C, C, C], &gl);
    t.set_cz_boundary_info().expect("boundaries");
    let x = t.dq[4] * gl[4] / (gl[4] - gl[5]);
    assert!(x > 0.0 && x < t.dq[4]);
    let want = (t.q[4] - x) * XMSTAR;
    let got = t.mass_conv_core(0.0);
    assert!(((got - want) / want).abs() < 1e-14, "{got:e} {want:e}");
    // A quarter of the cell below face 4 (0.02 of 0.08 in gradL - gradr).
    assert!((x / t.dq[4] - 0.25).abs() < 1e-14);
    assert_eq!(t.cz_bdy_mass().1[0], got);
}

#[test]
fn a_core_top_without_a_sign_change_sits_on_the_first_unmixed_face() {
    // gradL - gradr is negative on both faces around the top (the faces
    // are typed by another pass), so `cz_bdy_dq` stays zero.
    let gl = [0.3, 0.2, 0.1, 0.05, -0.01, -0.06, -0.1, -0.2];
    let mut t = table(&[N, N, N, N, N, C, C, C], &gl);
    t.set_cz_boundary_info().expect("boundaries");
    assert_eq!(t.cz_bdy_dq[4], 0.0);
    assert_eq!(t.mass_conv_core(0.0), t.q[4] * XMSTAR);
}

#[test]
fn a_gap_at_the_centre_counts_only_within_the_gap_limit() {
    // The central cell's face is unmixed, faces 4 to 6 convect: the region
    // starts at face 6, a cell's dq (1/8) above the inner face.
    let gl = [0.3, 0.2, 0.1, 0.05, -0.1, -0.1, -0.1, 0.1];
    let t = table(&[N, N, N, N, C, C, C, N], &[0.0; 8]);
    let (bot, top) = t.cz_bdy_mass();
    assert_eq!(bot, vec![t.q[6] * XMSTAR]);
    assert_eq!(top, vec![t.q[3] * XMSTAR]);
    assert_eq!(t.mass_conv_core(0.0), 0.0);
    assert_eq!(t.mass_conv_core(0.1), 0.0);
    // `cz_bot_mass <= m(nz) + dm_limit`: 2/8 <= 1/8 + 1/8 (`q` holds
    // eighths exactly).
    assert_eq!(t.mass_conv_core(0.125), t.q[3] * XMSTAR);
    // Still none with the sign change placed inside the gap cell.
    let mut s = table(&[N, N, N, N, C, C, C, N], &gl);
    s.set_cz_boundary_info().expect("boundaries");
    assert!(s.cz_bdy_dq[6] > 0.0);
    assert_eq!(s.mass_conv_core(0.0), 0.0);
}

#[test]
fn regions_closer_than_the_gap_limit_join_the_core() {
    // Core: faces 6-7; gap face 5 (1/8); shell: faces 3-4.
    let t = table(&[N, N, N, C, C, N, C, C], &[0.0; 8]);
    let (bot, top) = t.cz_bdy_mass();
    assert_eq!(bot.len(), 2);
    assert_eq!(t.mass_conv_core(0.0), top[0]);
    assert_eq!(t.mass_conv_core(0.1), top[0]);
    assert_eq!(t.mass_conv_core(0.2), top[1]);
    assert_eq!(top[1], t.q[2] * XMSTAR);
    // A negative limit is not clamped (`report.f90:461`): below minus the
    // inner face's `q` it finds no core even with the centre convecting.
    assert_eq!(t.mass_conv_core(-0.05), top[0]);
    assert_eq!(t.mass_conv_core(-0.2), 0.0);
}

/// Oracle: the inputs of MESA `26.4.1`'s `set_cz_bdy_mass` at its last
/// call of a step of `16M_predictive_mix` (model 230, a core top inside
/// its cell) give MESA's `cz_top_mass(1)` bit for bit and the history's
/// `mass_conv_core` within `1e-10` (the history value is
/// `cz_top_mass / Msun`, printed to 17 digits).
#[test]
fn mesa_faces_of_a_16m_step_give_mesas_history_core_mass() {
    let text = include_str!("data/mass_conv_core_mesa_16m_model230.txt");
    let hex =
        |s: &str| f64::from_bits(u64::from_str_radix(s, 16).expect("hex"));
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let head: Vec<f64> = lines
        .next()
        .expect("scalars")
        .split_whitespace()
        .map(hex)
        .collect();
    let [m_center, xmstar, bot1, top1, history] = head[..] else {
        panic!("five scalars");
    };
    let mut t = MixTable {
        m_center,
        xmstar,
        ..MixTable::default()
    };
    for l in lines {
        let w: Vec<&str> = l.split_whitespace().collect();
        t.class.push(match w[0] {
            "0" => N,
            "1" => C,
            o => panic!("mixing type {o}"),
        });
        t.q.push(hex(w[1]));
        t.cz_bdy_dq.push(hex(w[2]));
        t.m.push(hex(w[3]));
        t.dq.push(0.0);
    }
    assert_eq!(t.nz(), 314);
    let k_top = t.class.iter().rposition(|c| *c != C).expect("top");
    assert!(t.cz_bdy_dq[k_top] > 0.0, "the top is inside its cell");
    let (bot, top) = t.cz_bdy_mass();
    assert_eq!(bot[0].to_bits(), bot1.to_bits());
    assert_eq!(top[0].to_bits(), top1.to_bits());
    let got = t.mass_conv_core(0.0) / M_SUN;
    assert!(((got - history) / history).abs() < 1e-10, "{got} {history}");
    // Inside the cell, away from both of its faces.
    let (outer, inner) = (t.m[k_top] / M_SUN, t.m[k_top + 1] / M_SUN);
    assert!(inner < got && got < outer);
    assert!((outer - got).min(got - inner) > 1e-4 * history);
}

/// The envelope mass is the mass above the bottom of the outermost
/// convective region: `mstar` less the last bottom of
/// [`MixTable::cz_bdy_mass`] (its place inside its cell included), the
/// whole region when only the core convects, and zero without a region.
#[test]
fn the_envelope_mass_is_the_mass_above_the_bottom_of_the_outermost_region() {
    // Two regions: cells 1-2 (envelope) and 5-7 (core).
    let gl = [0.1, -0.2, -0.1, 0.05, 0.02, -0.06, -0.1, -0.2];
    let mut t = table(&[N, C, C, N, N, C, C, C], &gl);
    t.set_cz_boundary_info().expect("boundaries");
    let (bot, _) = t.cz_bdy_mass();
    assert_eq!(bot.len(), 2);
    let env = t.mass_conv_env();
    assert_eq!(env.to_bits(), (XMSTAR - bot[1]).to_bits());
    assert!(t.cz_bdy_dq[2] > 0.0, "the bottom is inside its cell");
    assert!((1.0 - t.q[2]) * XMSTAR < env && env < (1.0 - t.q[3]) * XMSTAR);
    // The core alone: the whole region, from the centre.
    let mut t = table(&[N, N, N, N, N, C, C, C], &gl);
    t.set_cz_boundary_info().expect("boundaries");
    assert_eq!(t.mass_conv_env().to_bits(), XMSTAR.to_bits());
    // No convective region.
    let t = table(&[N; 8], &[0.1; 8]);
    assert_eq!(t.mass_conv_env(), 0.0);
}

/// The default definition moves to an extra column `mass_conv_core_end`
/// only when the table's core is in use.
#[test]
fn the_table_core_adds_a_mass_conv_core_end_column() {
    let row = HistoryRow {
        model_number: 1,
        star_age: 1.0,
        log_dt: 0.0,
        dt: 1.0,
        num_zones: 10,
        star_mass: 16.0,
        log_l: 4.0,
        log_teff: 4.5,
        log_r: 0.7,
        log_lnuc: 4.0,
        log_lnuc_end_of_step: 4.0,
        log_lneu: 3.0,
        center_h1: 0.5,
        center_he4: 0.48,
        center_ye: 0.5,
        he_core_mass: 0.0,
        log_center_t: 7.5,
        log_center_rho: 0.8,
        mass_conv_core: 6.0,
        mass_conv_core_end: None,
        mass_conv_env: 0.0,
        mass_conv_env_end: None,
        conv_mx: None,
        surf_avg_omega_div_omega_crit: None,
        m_below_vesc: None,
        num_iters: 3,
        num_retries: 0,
        pp: 1.0,
        cno: 4.0,
        tri_alpha: -99.0,
        fe_core_mass: 1.25,
        fe_core_infall: 120.0,
        ..HistoryRow::default()
    };
    let plain = render_history(&[], &[row]);
    assert!(!plain.contains("mass_conv_core_end"));
    assert!(plain.contains("fe_core_mass"));
    assert!(plain.contains("fe_core_infall"));
    let plain_lines: Vec<&str> = plain.lines().collect();
    let plain_names: Vec<&str> = plain_lines[plain_lines.len() - 2]
        .split_whitespace()
        .collect();
    let plain_vals: Vec<&str> = plain_lines[plain_lines.len() - 1]
        .split_whitespace()
        .collect();
    let m_i = plain_names
        .iter()
        .position(|n| *n == "fe_core_mass")
        .unwrap();
    let v_i = plain_names
        .iter()
        .position(|n| *n == "fe_core_infall")
        .unwrap();
    assert!((plain_vals[m_i].parse::<f64>().unwrap() - 1.25).abs() < 1e-12);
    assert!((plain_vals[v_i].parse::<f64>().unwrap() - 120.0).abs() < 1e-12);
    let moved = row.with_table_core(Some(6.1 * M_SUN));
    assert_eq!(moved.mass_conv_core_end, Some(6.0));
    assert!((moved.mass_conv_core - 6.1).abs() < 1e-15);
    let kept = row.with_table_core(None);
    assert_eq!(
        (kept.mass_conv_core, kept.mass_conv_core_end),
        (6.0, Some(6.0))
    );
    let text = render_history(&[], &[moved]);
    let lines: Vec<&str> = text.lines().collect();
    let names: Vec<&str> = lines[lines.len() - 2].split_whitespace().collect();
    let values: Vec<&str> = lines[lines.len() - 1].split_whitespace().collect();
    assert_eq!(names.last(), Some(&"mass_conv_core_end"));
    assert_eq!(names.len(), values.len());
    assert_eq!(plain.lines().count(), text.lines().count());
}

/// Without overshooting or predictive mixing, the table still places the
/// core top inside its cell before the boundary masses are taken (MESA
/// calls `set_cz_boundary_info` for every table, `mix_info.f90:193-196`),
/// so the column does not sit on a face. Fixed mesh, a convective core,
/// glitch removal as the only table stage (`#2225`).
#[test]
fn a_table_without_overshoot_reports_the_core_top_inside_its_cell() {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.glitches = Some(spyres_next_star::glitches::Glitches::default());
    cfg.core_definition = spyres_next_star::recipe::CoreDefinition::Table;
    cfg.remesh = false;
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = 1e6 * YEAR;
    let faces: Vec<f64> =
        face_masses(&s.dm).iter().map(|m| m / M_SUN).collect();
    let out = evolve::<Exact>(&cfg, s, 0.0, 3, |_, _, _| {}).expect("run");
    let rows = &out.history[1..];
    assert!(!rows.is_empty());
    for r in rows {
        let core = r.mass_conv_core;
        assert!(core > 0.0, "model {}: no convective core", r.model_number);
        let k = faces.iter().rposition(|&m| m >= core).expect("inside");
        let (outer, inner) =
            (faces[k], faces.get(k + 1).copied().unwrap_or(0.0));
        assert!(
            inner < core && core < outer,
            "model {}: core {core} on a face ({inner}, {outer})",
            r.model_number
        );
    }
}

/// The history's `mass_conv_core` takes MESA's definition wherever the
/// mixing table exists, with the face definition as `mass_conv_core_end`
/// when that column is requested ([`StarConfig::core_end_column`]);
/// without the table it keeps the face definition and the settings say so,
/// and asking for the table's definition there stops the run with an
/// error that names it (`#2225`).
#[test]
fn the_core_column_follows_the_mixing_table_by_default_and_names_the_faces_without_one(
) {
    use spyres_next_star::recipe::CoreDefinition;
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = 1e6 * YEAR;
    let setting = |cfg: &StarConfig| {
        cfg.settings()
            .into_iter()
            .find(|(k, _)| *k == "core_definition")
            .map(|(_, v)| v)
            .expect("a core_definition setting")
    };

    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.remesh = false;
    // MESA's boundary rule, without the new-setup predictive mixing, so
    // that the run has no mixing table.
    cfg.predictive = spyres_next_star::predictive::Predictive::default();
    assert_eq!(cfg.core_definition, CoreDefinition::Auto);
    assert_eq!(setting(&cfg), "Auto (Faces: no mixing table)");
    let out = evolve::<Exact>(&cfg, s.clone(), 0.0, 2, |_, _, _| {})
        .expect("run without the table");
    assert!(out.history.iter().all(|r| r.mass_conv_core_end.is_none()));
    assert!(out.history.iter().all(|r| r.mass_conv_env_end.is_none()));

    cfg.glitches = Some(spyres_next_star::glitches::Glitches::default());
    assert_eq!(setting(&cfg), "Auto (Table)");
    let out = evolve::<Exact>(&cfg, s.clone(), 0.0, 2, |_, _, _| {})
        .expect("run with the table");
    assert!(out.history.len() > 1);
    // The face definitions are requested columns (off by default): the
    // row then skips both walks, and asking for either column leaves every
    // other column unchanged.
    assert!(out.history.iter().all(|r| r.mass_conv_core_end.is_none()));
    assert!(out.history.iter().all(|r| r.mass_conv_env_end.is_none()));
    assert!(out.steps.iter().all(|r| r.row_glc_calls == 0));
    for (core_end, env_end) in [(true, false), (false, true), (true, true)] {
        cfg.core_end_column = core_end;
        cfg.env_end_column = env_end;
        let with_end = evolve::<Exact>(&cfg, s.clone(), 0.0, 2, |_, _, _| {})
            .expect("run with the table and the face columns");
        assert_eq!(with_end.history.len(), out.history.len());
        for (a, b) in with_end.history.iter().zip(&out.history) {
            assert_eq!(a.mass_conv_core_end.is_some(), core_end);
            assert_eq!(a.mass_conv_env_end.is_some(), env_end);
            let mut a = *a;
            a.mass_conv_core_end = None;
            a.mass_conv_env_end = None;
            assert_eq!(format!("{a:?}"), format!("{b:?}"));
        }
    }
    cfg.core_end_column = false;
    cfg.env_end_column = false;

    cfg.glitches = None;
    cfg.core_definition = CoreDefinition::Table;
    let out = evolve::<Exact>(&cfg, s, 0.0, 2, |_, _, _| {}).expect("run");
    assert!(out.steps.is_empty(), "{} steps", out.steps.len());
    assert!(out.stop.contains("needs the mixing table"), "{}", out.stop);
}

#[test]
fn cut_core_convective_region_reports_top_mass_including_m_center() {
    use spyres_next_engine::state::{
        Derived, InnerBoundary, SpeciesMajor, State,
    };
    use spyres_next_num::Plain;
    use spyres_next_star::mixstages::mix_table;
    use spyres_next_star::mlt::FaceOut;

    let m_center = 1.4 * M_SUN;
    // Total mass 5.0 Msun: envelope 3.6 Msun split into 4 cells with
    // cell 0 = 0.093 Msun, so `m[1] = m_center + 3.507 = 4.907 Msun` at
    // face 1 (the first non-convective face above convective faces 2..=3).
    let dm = vec![0.093 * M_SUN, 0.500 * M_SUN, 2.000 * M_SUN, 1.007 * M_SUN];
    let nz = dm.len();
    let state = State {
        dm: dm.clone(),
        ln_rho: vec![0.0; nz],
        ln_t: vec![16.0; nz],
        ln_r: vec![24.0; nz],
        lum: vec![1.0e38; nz],
        vel: None,
        u: None,
        j_rot: None,
        x: SpeciesMajor::zeros(1, nz),
        age: 0.0,
        dt: 1.0,
        model_number: 1,
        inner: InnerBoundary {
            m: m_center,
            r: 1.0e6,
            l: 0.0,
        },
        fields: Vec::new(),
    };
    let mut derived = Derived::default();
    derived.eos.grad_ad.val = vec![0.4; nz];
    derived.eos.ln_p.val = vec![20.0; nz];
    let p = Plain::<Exact>::new;
    let face_out = FaceOut {
        grad_rad: p(0.5),
        grad_t: p(0.4),
        v_c: p(0.0),
        d_mix: p(0.0),
        h_p: p(1.0e10),
        y: p(0.1),
    };
    let prof = vec![
        (1.0, face_out, N),
        (1.0, face_out, N),
        (1.0, face_out, C),
        (1.0, face_out, C),
    ];
    let t = mix_table::<Exact>(
        &state,
        &derived,
        &prof,
        &[],
        (1.5, &[]),
        (&[(1.0, 1.0)], &[]),
    );
    let expected_inner = m_center + dm[nz - 1];
    assert_eq!(t.m[nz - 1], expected_inner);
    let want = 4.907 * M_SUN;
    let got = t.mass_conv_core(0.0);
    assert!(
        ((got - want) / want).abs() <= 1e-13,
        "got={} Msun want={} Msun",
        got / M_SUN,
        want / M_SUN
    );
}
