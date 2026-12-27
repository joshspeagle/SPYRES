// SPDX-License-Identifier: GPL-3.0-or-later
//! The rotational mixing coefficients
//! ([`spyres_next_star::rotation_coeffs`]) against MESA `26.4.1` itself:
//! an instrumented copy of the reference build wrote, in exact
//! hexadecimal, every input of `update_rotation_mixing_info` just before
//! the call (`rmix_in`) and its outputs just after (`rmix_out`), at chosen
//! models of `star/conserve_angular_momentum` and
//! `star/high_rot_darkening`, each run's history and final model
//! byte-equal to the stored reference run. `SPYRES_ROTMIX` names the
//! directory holding `<case>/rotdump/cNNNNNN.txt` (cell inputs) and
//! `mNNNNNN.txt` (rotation arrays).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use spyres_const::MixingType;
use spyres_next_star::rotation_coeffs::{
    rotation_mixing, RotMix, RotMixControls, RotMixInput, StPrevious,
};

fn hex(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).expect("hex"))
}

/// One dump block: its tag, header words, columns by name, and the
/// previous-mesh rows of a cell dump.
struct Block {
    tag: String,
    head: Vec<String>,
    cols: HashMap<String, Vec<f64>>,
    prev: HashMap<String, Vec<f64>>,
}

impl Block {
    fn col(&self, name: &str) -> &[f64] {
        self.cols
            .get(name)
            .unwrap_or_else(|| panic!("column {name}"))
    }
}

fn read(path: &Path) -> Vec<Block> {
    let text = std::fs::read_to_string(path).expect("dump");
    let mut out: Vec<Block> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut in_prev = false;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("#tag ") {
            let w: Vec<String> =
                rest.split_whitespace().map(String::from).collect();
            out.push(Block {
                tag: w[0].clone(),
                head: w,
                cols: HashMap::new(),
                prev: HashMap::new(),
            });
            in_prev = false;
        } else if let Some(rest) = line.strip_prefix("#cols ") {
            names = rest.split_whitespace().map(String::from).collect();
        } else if let Some(rest) = line.strip_prefix("#prev ") {
            names = rest
                .split_whitespace()
                .filter(|w| w.parse::<usize>().is_err())
                .map(String::from)
                .collect();
            in_prev = true;
        } else if !line.trim().is_empty() {
            let b = out.last_mut().expect("block");
            let w: Vec<&str> = line.split_whitespace().collect();
            let dst = if in_prev { &mut b.prev } else { &mut b.cols };
            for (name, v) in names.iter().skip(1).zip(&w[1..]) {
                dst.entry(name.clone()).or_default().push(hex(v));
            }
        }
    }
    out
}

fn dump_dir() -> Option<PathBuf> {
    if let Ok(d) = std::env::var("SPYRES_ROTMIX") {
        return Some(PathBuf::from(d));
    }
    let skip =
        std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
    assert!(
        skip,
        "SPYRES_ROTMIX unset: set it, or SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
    );
    println!("SKIPPED: SPYRES_ROTMIX unset");
    None
}

/// The case's controls: MESA defaults plus its inlist
/// (`inlist_conserve_J`, `inlist_high_rot_darkening`).
fn controls(case: &str) -> RotMixControls {
    let mut c = RotMixControls::default();
    match case {
        "conserve_angular_momentum" => {
            c.am_nu_visc_factor = 0.0;
            c.am_d_mix_factor = 0.033_333_333_333_333_3;
            c.d_sh_factor = 1.0;
            c.d_ssi_factor = 1.0;
            c.d_es_factor = 1.0;
            c.d_gsf_factor = 1.0;
            c.d_st_factor = 1.0;
            c.clip_d_limit = 10.0;
            c.d_omega_flag = true;
        }
        "high_rot_darkening" => {
            c.am_nu_st_factor = 1.0;
            c.am_nu_sh_factor = 0.0;
            c.d_gsf_factor = 1.0;
            c.d_es_factor = 1.0;
            c.d_ssi_factor = 1.0;
            c.d_dsi_factor = 1.0;
            c.am_d_mix_factor = 0.0333;
            c.am_gradmu_factor = 0.1;
        }
        _ => panic!("{case}"),
    }
    c
}

/// MESA's arrays after the call, by the names in the dumps, against ours.
fn fields<'a>(
    got: &'a RotMix,
    c_out: &'a Block,
    m_out: &'a Block,
) -> Vec<(&'static str, &'a [f64], &'a [f64])> {
    vec![
        ("D_visc", &got.d_visc, c_out.col("D_visc")),
        (
            "richardson_number",
            &got.richardson_number,
            c_out.col("richardson_number"),
        ),
        ("omega_shear", &got.omega_shear, c_out.col("omega_shear")),
        ("domega_dlnR", &got.domega_dlnr, c_out.col("domega_dlnR")),
        ("dynamo_B_r", &got.dynamo_b_r, c_out.col("dynamo_B_r")),
        ("dynamo_B_phi", &got.dynamo_b_phi, c_out.col("dynamo_B_phi")),
        ("D_DSI", &got.d_dsi, m_out.col("D_DSI")),
        ("D_SH", &got.d_sh, m_out.col("D_SH")),
        ("D_SSI", &got.d_ssi, m_out.col("D_SSI")),
        ("D_ES", &got.d_es, m_out.col("D_ES")),
        ("D_GSF", &got.d_gsf, m_out.col("D_GSF")),
        ("D_ST", &got.d_st, m_out.col("D_ST")),
        ("nu_ST", &got.nu_st, m_out.col("nu_ST")),
        ("D_omega", &got.d_omega, m_out.col("D_omega")),
        (
            "D_mix_rotation",
            &got.d_mix_rotation,
            c_out.col("D_mix_rotation"),
        ),
        ("D_mix", &got.d_mix, c_out.col("D_mix")),
        (
            "am_nu_non_rot",
            &got.am_nu_non_rot,
            c_out.col("am_nu_non_rot"),
        ),
        ("am_nu_rot", &got.am_nu_rot, m_out.col("am_nu_rot")),
        ("am_nu_omega", &got.am_nu_omega, m_out.col("am_nu_omega")),
        ("am_nu_j", &got.am_nu_j, m_out.col("am_nu_j")),
    ]
}

/// Faces differing from MESA in any bit, per field, over every call.
fn check(case: &str) -> HashMap<&'static str, (usize, usize, f64)> {
    let mut tally: HashMap<&'static str, (usize, usize, f64)> = HashMap::new();
    let Some(dir) = dump_dir() else {
        return tally;
    };
    let dir = dir.join(case).join("rotdump");
    let mut models: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("rotdump")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.file_name().unwrap().to_string_lossy().starts_with('c'))
        .collect();
    models.sort();
    assert!(!models.is_empty(), "{case}: no cell dumps");
    let c = controls(case);
    let kap = |zbar: f64, lrho: f64, lt: f64| -> Result<f64, String> {
        spyres_kap::conduction::do_electron_conduction_blouin(zbar, lrho, lt)
            .map(|v| v.0)
            .map_err(|e| e.to_string())
    };
    let (mut calls, mut skipped) = (0, 0);
    for cpath in models {
        let name = cpath.file_name().unwrap().to_string_lossy().to_string();
        let mpath = dir.join(name.replacen('c', "m", 1));
        let cb = read(&cpath);
        let mb: Vec<Block> = read(&mpath)
            .into_iter()
            .filter(|b| b.tag.starts_with("rmix"))
            .collect();
        assert_eq!(cb.len(), mb.len(), "{name}: rmix blocks");
        for i in (0..cb.len()).step_by(2) {
            let (ci, co, mi, mo) = (&cb[i], &cb[i + 1], &mb[i], &mb[i + 1]);
            assert_eq!(
                (ci.tag.as_str(), co.tag.as_str()),
                ("rmix_in", "rmix_out")
            );
            // head: 0 tag, 1 model, 2 nz, 3 dt, 4 R_center, 5 M_center,
            // 6 xmstar, 7 mstar, 8 mstar_old, 9 prev_nz, 10
            // prev_mesh_have_ST_start_info, 11 doing_relax, 12
            // doing_first_model_of_run, 13 doing_finish_load_model, 14
            // have_ST_start_info
            let flag = |j: usize| ci.head[j] == "T";
            if flag(13) {
                skipped += 1; // doing_finish_load_model: refused
                continue;
            }
            calls += 1;
            let mt: Vec<MixingType> = ci
                .col("mixing_type")
                .iter()
                .map(|v| MixingType::from_code(*v as i32).expect("mixing type"))
                .collect();
            let x = RotMixInput {
                r: ci.col("r"),
                m: ci.col("m"),
                q: ci.col("q"),
                lum: ci.col("L"),
                j_rot: ci.col("j_rot"),
                omega: ci.col("omega"),
                grad_t: ci.col("gradT"),
                grada_face: ci.col("grada_face"),
                grav: ci.col("grav"),
                cgrav: ci.col("cgrav"),
                grad_density: ci.col("grad_density"),
                grad_temperature: ci.col("grad_temperature"),
                smoothed_brunt_b: ci.col("smoothed_brunt_B"),
                mixing_type: &mt,
                tau: ci.col("tau"),
                ln_t: ci.col("lnT"),
                rho: ci.col("rho"),
                t: ci.col("T"),
                peos: ci.col("Peos"),
                csound: ci.col("csound"),
                cp: ci.col("cp"),
                cv: ci.col("Cv"),
                chi_rho: ci.col("chiRho"),
                chi_t: ci.col("chiT"),
                abar: ci.col("abar"),
                zbar: ci.col("zbar"),
                opacity: ci.col("opacity"),
                gamma1: ci.col("gamma1"),
                eps_nuc: ci.col("eps_nuc"),
                eps_nuc_neu_total: ci.col("eps_nuc_neu_total"),
                non_nuc_neu: ci.col("non_nuc_neu"),
                dm: ci.col("dm"),
                dq: ci.col("dq"),
                d_mix_non_rotation: ci.col("D_mix_non_rotation"),
                r_center: hex(&ci.head[4]),
                dt: hex(&ci.head[3]),
                mstar_old: hex(&ci.head[8]),
            };
            let empty: Vec<f64> = Vec::new();
            let pv = |n: &str| ci.prev.get(n).map_or(&empty[..], |v| &v[..]);
            let prev = StPrevious {
                dq: pv("prev_mesh_dq"),
                d_st_start: pv("prev_mesh_D_ST_start"),
                nu_st_start: pv("prev_mesh_nu_ST_start"),
                active: flag(10) && !flag(11) && !flag(12),
            };
            // relax_omega turns rotational mixing of species off while it
            // runs (relax.f90:1287-1289), as the relaxation of
            // high_rot_darkening's start does.
            let mut c = c.clone();
            if flag(11) {
                c.am_d_mix_factor = 0.0;
            }
            let got = rotation_mixing(&x, &c, &prev, &kap)
                .unwrap_or_else(|e| panic!("{name} call {}: {e}", i / 2 + 1));
            let _ = mi;
            for (field, ours, mesa) in fields(&got, co, mo) {
                let e = tally.entry(field).or_insert((0, 0, 0.0));
                for (k, (g, w)) in ours.iter().zip(mesa).enumerate() {
                    if w.to_bits() == u64::MAX {
                        continue; // array not associated in MESA
                    }
                    // MESA never sets D_mix_rotation(1): its loop starts
                    // at face 2 (mix_info.f90:1597), so face 1 holds
                    // whatever the memory held (not read by MESA either).
                    if field == "D_mix_rotation" && k == 0 {
                        continue;
                    }
                    e.1 += 1;
                    if g.to_bits() != w.to_bits() {
                        e.0 += 1;
                        if *w != 0.0 {
                            e.2 = e.2.max(((g - w) / w).abs());
                        } else {
                            e.2 = f64::INFINITY;
                        }
                    }
                }
            }
        }
    }
    let mut keys: Vec<_> = tally.keys().copied().collect();
    keys.sort_unstable();
    for k in keys {
        let (bad, n, rel) = tally[k];
        println!("{case} {k}: {bad} of {n} faces differ, max rel {rel:.3e}");
    }
    println!("{case}: {calls} calls, {skipped} skipped (finish_load_model)");
    for (field, (bad, n, _)) in &tally {
        assert!(*n > 0, "{case} {field}: nothing compared");
        assert_eq!(*bad, 0, "{case} {field}: differs from MESA");
    }
    tally
}

#[test]
fn every_rotation_coefficient_of_conserve_angular_momentum_is_mesas_bit_for_bit(
) {
    check("conserve_angular_momentum");
}

#[test]
fn every_rotation_coefficient_of_high_rot_darkening_is_mesas_bit_for_bit() {
    check("high_rot_darkening");
}

/// The omega mesh function ([`spyres_next_star::rotation_mesh`]) reads
/// `omega` formed from `j_rot` on the radii and masses (`set_i_rot`,
/// `set_omega`); MESA's own `s% omega` at each dumped call of
/// `conserve_angular_momentum` (rotation without `w_div_wc_flag`) is that
/// value bit for bit.
#[test]
fn omega_formed_from_j_rot_is_mesas_omega_bit_for_bit() {
    use spyres_next_num::Exact;
    use spyres_next_star::rotation::{RotationControls, RotationInfo};
    let Some(dir) = dump_dir() else {
        return;
    };
    let dir = dir.join("conserve_angular_momentum").join("rotdump");
    let (mut calls, mut faces) = (0, 0);
    for e in std::fs::read_dir(&dir).expect("rotdump") {
        let p = e.expect("entry").path();
        if !p.file_name().unwrap().to_string_lossy().starts_with('c') {
            continue;
        }
        for b in read(&p).iter().filter(|b| b.tag == "rmix_in") {
            let info = RotationInfo::form::<Exact>(
                b.col("r"),
                b.col("m"),
                b.col("j_rot"),
                b.col("cgrav")[0],
                &RotationControls::default(),
            );
            for (k, (g, w)) in info.omega.iter().zip(b.col("omega")).enumerate()
            {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "{}: face {}: {g:e} vs MESA {w:e}",
                    p.display(),
                    k + 1
                );
            }
            calls += 1;
            faces += info.omega.len();
        }
    }
    println!("{calls} calls, {faces} faces");
    assert!(calls > 0, "no rmix_in blocks");
}
