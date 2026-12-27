// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle tests for [`spyres_next_star::write_mod`]:
//! 1. Byte-for-byte parity with frozen `spyres_star::io::model_io::write_mod_data`.
//! 2. Round-trip fidelity through `spyres_next_star::init_mod::load_mod_str`.
//! 3. Fail-closed refusal of every unsupported `.mod` flag.

use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
use spyres_next_star::consts::{M_SUN, YEAR};
use spyres_next_star::conv_speed;
use spyres_next_star::init_mod::{load_mod_str, StartOverrides};
use spyres_next_star::species::Species;
use spyres_next_star::write_mod::{
    format_mod, ModMeta, PrevModelFooter, UnsupportedModFlags, MESA_VERSION_TAG,
};
use spyres_star::io::model_io::{write_mod_data, ModWriteData};

fn basic_species() -> Species {
    Species::of_net_name("basic.net").expect("basic.net")
}

fn sample_state(sp: &Species, with_vel: bool, with_vc: bool) -> State {
    let nz = 3;
    let nsp = sp.n();
    let mut x = SpeciesMajor::zeros(nsp, nz);
    for k in 0..nz {
        let h = 0.70 - 0.1 * (k as f64);
        let he = 0.28 + 0.1 * (k as f64);
        let rem = 1.0 - h - he;
        for s in 0..nsp {
            let v = if s == sp.h1 {
                h
            } else if s == sp.he4 {
                he
            } else {
                rem / ((nsp - 2) as f64)
            };
            x.set(s, k, v);
        }
    }
    let mut st = State {
        dm: vec![0.2 * M_SUN, 0.3 * M_SUN, 0.5 * M_SUN],
        ln_rho: vec![-12.5, -2.25, 4.5],
        ln_t: vec![8.5, 13.25, 16.5],
        ln_r: vec![24.5, 23.75, 22.5],
        lum: vec![3.8e33, 3.5e33, 1.2e33],
        vel: with_vel.then(|| vec![1.5e2, 0.5e2, -0.25e2]),
        j_rot: None,
        x,
        age: 1.25e9 * YEAR,
        dt: 1.0e6 * YEAR,
        model_number: 42,
        inner: InnerBoundary::default(),
        fields: Vec::new(),
    };
    if with_vc {
        conv_speed::store(&mut st, vec![0.0, 2.5e4, 1.25e4]);
    }
    st
}

fn to_frozen<'a>(
    st: &'a State,
    meta: &'a ModMeta<'_>,
    iso_names: &'a [String],
    dq: &'a [f64],
    xa: &'a [f64],
    vc: Option<&'a [f64]>,
) -> ModWriteData<'a> {
    let nz = st.n_zones();
    let xmstar: f64 = st.dm.iter().sum();
    let mut cols: Vec<(&'a str, &'a [f64])> = vec![("L", &st.lum), ("dq", dq)];
    if let Some(v) = st.vel.as_deref() {
        cols.push(("v", v));
    }
    if let Some(c) = vc {
        cols.push(("mlt_vc", c));
    }
    ModWriteData {
        version_number: meta.version_number,
        star_mass: (st.inner.m + xmstar) / M_SUN,
        model_number: st.model_number as i64,
        star_age: st.age / YEAR,
        initial_z: meta.initial_z,
        net_name: meta.net_name,
        iso_names,
        m_center: st.inner.m,
        xmstar,
        r_center: st.inner.r,
        v_center: meta.v_center,
        l_center: st.inner.l,
        tau_factor: meta.tau_factor,
        tsurf_factor: meta.tsurf_factor,
        opacity_factor: meta.opacity_factor,
        crystal_core_boundary_mass: meta.crystal_core_boundary_mass,
        teff: meta.teff,
        powers: meta.powers,
        total_energy: meta.total_energy,
        cumulative_energy_error: meta.cumulative_energy_error,
        num_retries: meta.num_retries,
        rti_flag: false,
        v_flag: st.vel.is_some(),
        u_flag: false,
        rotation_flag: false,
        rsp_flag: false,
        rsp2_flag: false,
        write_mlt_vc: vc.is_some(),
        prev: meta
            .prev
            .map(|p| (p.n_shells as i64, p.mass_g, p.dt_s, p.dt_next_s)),
        cols,
        lnd: &st.ln_rho,
        ln_t: &st.ln_t,
        ln_r: &st.ln_r,
        xa,
        nz,
    }
}

fn check_matches_frozen(st: &State, sp: &Species, meta: &ModMeta<'_>) {
    let nz = st.n_zones();
    let nsp = sp.n();
    let xmstar: f64 = st.dm.iter().sum();
    let dq: Vec<f64> = st.dm.iter().map(|&dm| dm / xmstar).collect();
    let mut xa = Vec::with_capacity(nz * nsp);
    for k in 0..nz {
        for s in 0..nsp {
            xa.push(st.x.get(s, k));
        }
    }
    let iso_names: Vec<String> = sp.names().to_vec();
    let vc = st.field(conv_speed::MLT_VC).map(|f| f.values.as_slice());
    let got = format_mod(st, sp, meta).expect("format_mod");
    let expect = write_mod_data(&to_frozen(st, meta, &iso_names, &dq, &xa, vc))
        .expect("frozen write_mod_data");
    assert_eq!(got, expect, "byte-for-byte mismatch vs frozen writer");
}

#[test]
fn matches_frozen_writer_byte_for_byte_across_supported_shapes() {
    let sp = basic_species();

    // 1. Plain model (no v, no mlt_vc, no prev).
    let st_plain = sample_state(&sp, false, false);
    let mut meta_plain = ModMeta::new("basic.net", 0.02);
    meta_plain.teff = 5772.0;
    // Powers nobody supplied are written as MESA's "not set", never as zero.
    assert_eq!(meta_plain.powers, [-1.0; 5]);
    meta_plain.powers = [1.0, 0.99, 0.01, 0.0, 0.0];
    check_matches_frozen(&st_plain, &sp, &meta_plain);

    // 2. With velocity, mlt_vc, and previous-model footer (file_type = 44).
    let st_full = sample_state(&sp, true, true);
    let mut meta_full = ModMeta::new("basic.net", 0.01);
    meta_full.teff = 6200.0;
    meta_full.num_retries = 3;
    meta_full.prev = Some(PrevModelFooter {
        n_shells: 3,
        mass_g: 1.0 * M_SUN,
        dt_s: 1.0e6 * YEAR,
        dt_next_s: 1.2e6 * YEAR,
    });
    check_matches_frozen(&st_full, &sp, &meta_full);

    // 3. Non-zero inner boundary, optional factors, and |total_energy| > 1.
    let mut st_core = sample_state(&sp, false, true);
    st_core.inner = InnerBoundary {
        m: 0.25 * M_SUN,
        r: 1.5e9,
        l: 2.0e34,
    };
    let mut meta_core = ModMeta::new("basic.net", 0.015);
    meta_core.v_center = 1.0e3;
    meta_core.tau_factor = 10.0;
    meta_core.tsurf_factor = 1.5;
    meta_core.opacity_factor = 0.8;
    meta_core.crystal_core_boundary_mass = 0.12;
    meta_core.total_energy = -3.5e48;
    meta_core.cumulative_energy_error = 1.25e42;
    check_matches_frozen(&st_core, &sp, &meta_core);
}

#[test]
fn round_trips_through_init_mod_loader() {
    let sp = basic_species();
    let st = sample_state(&sp, true, true);
    let mut meta = ModMeta::new("basic.net", 0.02);
    meta.teff = 5800.0;
    meta.prev = Some(PrevModelFooter {
        n_shells: 3,
        mass_g: 1.0 * M_SUN,
        dt_s: 1.0e6 * YEAR,
        dt_next_s: 1.25e6 * YEAR,
    });
    let text = format_mod(&st, &sp, &meta).expect("format_mod");
    assert!(text.contains(MESA_VERSION_TAG));

    let loaded =
        load_mod_str(&text, &sp, &StartOverrides::default()).expect("load");
    assert_eq!(loaded.header.model_number, st.model_number);
    assert_eq!(loaded.header.n_shells, st.n_zones());
    assert_eq!(loaded.header.net_name, "basic.net");
    assert_eq!(loaded.dt_next, Some(1.25e6 * YEAR));
    assert!((loaded.state.age - st.age).abs() / st.age < 1e-15);
    for k in 0..st.n_zones() {
        assert!((loaded.state.ln_rho[k] - st.ln_rho[k]).abs() < 1e-14);
        assert!((loaded.state.ln_t[k] - st.ln_t[k]).abs() < 1e-14);
        assert!((loaded.state.ln_r[k] - st.ln_r[k]).abs() < 1e-14);
        assert!(
            (loaded.state.lum[k] - st.lum[k]).abs() / st.lum[k].abs() < 1e-15
        );
        assert!((loaded.state.dm[k] - st.dm[k]).abs() / st.dm[k].abs() < 1e-15);
        for s in 0..sp.n() {
            assert!((loaded.state.x.get(s, k) - st.x.get(s, k)).abs() < 1e-15);
        }
    }
    assert_eq!(
        loaded.state.vel.as_deref().unwrap().len(),
        st.vel.as_deref().unwrap().len()
    );
    for (a, b) in loaded
        .state
        .vel
        .as_deref()
        .unwrap()
        .iter()
        .zip(st.vel.as_deref().unwrap())
    {
        assert!((a - b).abs() / b.abs().max(1.0) < 1e-15);
    }
    let vc_in = st.field(conv_speed::MLT_VC).unwrap().values.as_slice();
    let vc_out = loaded
        .state
        .field(conv_speed::MLT_VC)
        .unwrap()
        .values
        .as_slice();
    for (a, b) in vc_out.iter().zip(vc_in) {
        assert!((a - b).abs() / b.abs().max(1.0) < 1e-15);
    }
}

#[test]
fn unsupported_flags_and_j_rot_are_refused_by_name() {
    let sp = basic_species();
    let st = sample_state(&sp, false, false);
    let cases = [
        (
            UnsupportedModFlags {
                lnpgas: true,
                ..UnsupportedModFlags::default()
            },
            "lnPgas",
        ),
        (
            UnsupportedModFlags {
                rotation: true,
                ..UnsupportedModFlags::default()
            },
            "rotation",
        ),
        (
            UnsupportedModFlags {
                rsp2: true,
                ..UnsupportedModFlags::default()
            },
            "RSP2",
        ),
        (
            UnsupportedModFlags {
                rti: true,
                ..UnsupportedModFlags::default()
            },
            "RTI",
        ),
        (
            UnsupportedModFlags {
                u: true,
                ..UnsupportedModFlags::default()
            },
            "u",
        ),
        (
            UnsupportedModFlags {
                d_omega: true,
                ..UnsupportedModFlags::default()
            },
            "D_omega",
        ),
        (
            UnsupportedModFlags {
                am_nu_rot: true,
                ..UnsupportedModFlags::default()
            },
            "am_nu_rot",
        ),
        (
            UnsupportedModFlags {
                rsp: true,
                ..UnsupportedModFlags::default()
            },
            "RSP",
        ),
        (
            UnsupportedModFlags {
                no_l_basic_variable: true,
                ..UnsupportedModFlags::default()
            },
            "no_L_basic_variable",
        ),
    ];
    for (flags, token) in cases {
        let mut meta = ModMeta::new("basic.net", 0.02);
        meta.unsupported = flags;
        let err = format_mod(&st, &sp, &meta)
            .expect_err("expected refusal")
            .to_string();
        assert!(err.contains(token), "expected {token} in {err}");
    }

    let mut st_rot = sample_state(&sp, false, false);
    st_rot.j_rot = Some(vec![1.0; st_rot.n_zones()]);
    let meta = ModMeta::new("basic.net", 0.02);
    let err = format_mod(&st_rot, &sp, &meta)
        .expect_err("expected j_rot refusal")
        .to_string();
    assert!(err.contains("j_rot"), "{err}");
}

#[test]
fn a_header_value_that_is_not_finite_is_refused_by_name() {
    let sp = basic_species();
    let st = sample_state(&sp, false, false);
    let mut meta = ModMeta::new("basic.net", 0.02);
    meta.cumulative_energy_error = f64::NAN;
    let err = format_mod(&st, &sp, &meta)
        .expect_err("expected refusal")
        .to_string();
    assert!(err.contains("cumulative_energy_error"), "{err}");
}
