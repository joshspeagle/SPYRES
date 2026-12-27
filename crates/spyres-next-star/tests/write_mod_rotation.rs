// SPDX-License-Identifier: GPL-3.0-or-later
//! A rotating model written with MESA's `omega` and `j_rot` columns
//! (`write_model.f90:80-81,90-93,199-201,266-267`) and loaded back gives
//! the same state bit for bit, and writing the loaded state again gives
//! the same file byte for byte (`#2225`).

use spyres_next_engine::state::State;
use spyres_next_num::Exact;
use spyres_next_star::init_mod::{load_mod_str, StartOverrides};
use spyres_next_star::rotation::{state_omega, StructureRotation};
use spyres_next_star::rotation_run::{RotationRun, UniformOmega};
use spyres_next_star::species::Species;
use spyres_next_star::write_mod::{format_mod, ModMeta, PrevModelFooter};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

fn rotating_toy() -> State {
    let toy = ToyConfig::baseline(1.5).with_resolution(1.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    let rot = StructureRotation::default();
    let run = RotationRun {
        start: Some(UniformOmega::SurfaceV(10.0)),
        ..RotationRun::default()
    };
    run.start_rotation(&mut s, &rot.controls).expect("start");
    // Differential rotation, so every cell's j_rot is its own.
    let nz = s.n_zones();
    if let Some(j) = s.j_rot.as_mut() {
        for (k, v) in j.iter_mut().enumerate() {
            *v *= 1.0 + 0.1 * k as f64 / nz as f64;
        }
    }
    s
}

fn bits(a: &[f64]) -> Vec<u64> {
    a.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn a_rotating_model_round_trips_through_write_and_load() {
    let sp = Species::of_net_name("basic.net").expect("basic.net");
    let s = rotating_toy();
    let controls = StructureRotation::default().controls;
    let omega = state_omega::<Exact>(&s, &controls).expect("omega");
    let mut meta = ModMeta::new("basic.net", 0.02);
    meta.omega = Some(&omega);
    let text = format_mod(&s, &sp, &meta).expect("write");

    let head = text.lines().nth(2).expect("file_type line");
    let file_type: u32 = head
        .split_whitespace()
        .next()
        .and_then(|t| t.parse().ok())
        .expect("file_type");
    assert_eq!(file_type & (1 << 4 | 1 << 12), 1 << 4 | 1 << 12, "{head}");
    assert!(
        head.contains(
            ", angular velocities (omega), specific angular momentum (j_rot)."
        ),
        "{head}"
    );
    let cols = text
        .lines()
        .find(|l| l.trim_start().starts_with("lnd"))
        .expect("column header");
    let names: Vec<&str> = cols.split_whitespace().collect();
    assert_eq!(
        &names[..7],
        ["lnd", "lnT", "lnR", "L", "dq", "omega", "j_rot"]
    );

    let back =
        load_mod_str(&text, &sp, &StartOverrides::default()).expect("load");
    let t = &back.state;
    let j0 = s.j_rot.as_deref().expect("j_rot");
    let j1 = t.j_rot.as_deref().expect("loaded j_rot");
    assert_eq!(bits(j1), bits(j0), "j_rot");
    for (name, a, b) in [
        ("ln_rho", &s.ln_rho, &t.ln_rho),
        ("ln_t", &s.ln_t, &t.ln_t),
        ("ln_r", &s.ln_r, &t.ln_r),
        ("lum", &s.lum, &t.lum),
    ] {
        assert_eq!(bits(a), bits(b), "{name}");
    }
    let omega_back = state_omega::<Exact>(t, &controls).expect("omega");
    assert_eq!(bits(&omega_back), bits(&omega), "omega formed on load");

    let mut meta2 = ModMeta::new("basic.net", 0.02);
    meta2.omega = Some(&omega_back);
    let again = format_mod(t, &sp, &meta2).expect("write again");
    assert!(again == text, "the loaded model writes the same file");
}

#[test]
fn omega_and_j_rot_are_written_together_or_not_at_all() {
    let sp = Species::of_net_name("basic.net").expect("basic.net");
    let s = rotating_toy();
    let meta = ModMeta::new("basic.net", 0.02);
    let err = format_mod(&s, &sp, &meta).expect_err("j_rot without omega");
    assert!(err.to_string().contains("no omega"), "{err}");
    let mut plain = s.clone();
    plain.j_rot = None;
    let omega = vec![0.0; plain.n_zones()];
    let mut meta = ModMeta::new("basic.net", 0.02);
    meta.omega = Some(&omega);
    let err = format_mod(&plain, &sp, &meta).expect_err("omega alone");
    assert!(err.to_string().contains("without j_rot"), "{err}");
}

/// MESA `26.4.1`'s saved model of `conserve_angular_momentum`
/// (`final.mod`, rotating, with `v` and `mlt_vc`), loaded and written
/// again: the `file_type` line, the column names and every `j_rot` field
/// are MESA's byte for byte.
///
/// The `omega` column is not MESA's: this engine writes `j_rot / i_rot`
/// with `w` and `i_rot` formed from `j_rot` on the final structure, as
/// MESA's loader forms `omega` (`use_xh_to_update_i_rot`,
/// `read_model.f90:107-116`), while MESA writes the `omega` of its last
/// transport solve, whose `i_rot` was formed before that solve moved
/// `j_rot`. Both loaders drop the column, so a restart reads the same
/// model; the measured difference is printed.
#[test]
fn mesas_rotating_model_is_written_again_with_mesas_columns() {
    let Some(runs) = std::env::var_os("SPYRES_MESA_RUNS") else {
        assert!(
            std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0"),
            "SPYRES_MESA_RUNS unset"
        );
        return;
    };
    let path = std::path::Path::new(&runs)
        .join("star/conserve_angular_momentum/final.mod");
    let mesa = std::fs::read_to_string(&path).expect("MESA final.mod");
    let sp = Species::of_net_name("basic.net").expect("basic.net");
    let back =
        load_mod_str(&mesa, &sp, &StartOverrides::default()).expect("load");
    let controls = StructureRotation::default().controls;
    let omega = state_omega::<Exact>(&back.state, &controls).expect("omega");
    let h = &back.header;
    let mut meta = ModMeta::new(&h.net_name, h.initial_z);
    meta.teff = h.teff;
    meta.omega = Some(&omega);
    if let (Some(n), Some(m), Some(dt), Some(next)) = (
        back.prev_n_shells,
        back.prev_mass_g,
        back.prev_dt,
        back.dt_next,
    ) {
        meta.prev = Some(PrevModelFooter {
            n_shells: n,
            mass_g: m,
            dt_s: dt,
            dt_next_s: next,
        });
    }
    let ours = format_mod(&back.state, &sp, &meta).expect("write");

    let line = |t: &str, n: usize| t.lines().nth(n).unwrap_or("").to_owned();
    assert_eq!(line(&ours, 2), line(&mesa, 2), "file_type line");
    let cols = |t: &str| {
        t.lines()
            .find(|l| l.trim_start().starts_with("lnd"))
            .map(|l| {
                l.split_whitespace().map(str::to_owned).collect::<Vec<_>>()
            })
            .expect("column header")
    };
    let names = cols(&mesa);
    assert_eq!(cols(&ours), names, "column names");
    let iw = 1 + names.iter().position(|c| c == "omega").expect("omega");
    let ij = 1 + names.iter().position(|c| c == "j_rot").expect("j_rot");
    let rows = |t: &str| {
        t.lines()
            .map(|l| l.split_whitespace().collect::<Vec<_>>())
            .filter(|f| {
                f.len() == names.len() + 1 && f[0].parse::<usize>().is_ok()
            })
            .map(|f| (f[iw].to_owned(), f[ij].to_owned()))
            .collect::<Vec<_>>()
    };
    let (a, b) = (rows(&ours), rows(&mesa));
    assert_eq!(a.len(), back.state.n_zones());
    assert_eq!(a.len(), b.len());
    let j_differ = a.iter().zip(&b).filter(|(x, y)| x.1 != y.1).count();
    let w_differ = a.iter().zip(&b).filter(|(x, y)| x.0 != y.0).count();
    let f = |t: &str| t.replace('D', "e").parse::<f64>().expect("number");
    let worst = a
        .iter()
        .zip(&b)
        .map(|(x, y)| ((f(&x.0) - f(&y.0)) / f(&y.0)).abs())
        .fold(0.0_f64, f64::max);
    println!("omega worst relative difference {worst:e}");
    println!(
        "cells {}: j_rot differ {j_differ}, omega differ {w_differ}",
        a.len()
    );
    assert_eq!(j_differ, 0, "j_rot fields");
    let _ = w_differ;
}
