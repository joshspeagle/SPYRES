// SPDX-License-Identifier: GPL-3.0-or-later
//! Byte-for-byte check of the `.mod` writer (`do_write_model`,
//! `star/private/write_model.f90:34-279`) against every `.mod` file MESA
//! 26.4.1 wrote in the stored reference runs (`mesa_histories` bundle,
//! `runs/<suite>/<case>/**.mod`, the files whose property list carries
//! `version_number 'r26.4.1'`; input models copied from older MESA releases
//! are skipped).
//!
//! Each file is read back into [`ModWriteData`]: every value MESA printed
//! with 17 significant digits round-trips to the same binary64, and the
//! derived values (`M_center/Msun`, `R_center/Rsun`, the average core
//! density, `L_center/Lsun`, the core `eps`, `cumulative_error/total_energy`
//! and its `log10`) are recomputed by the writer from the read primaries, so
//! the check covers the formats, the rounding modes (`1PD26.16` default
//! rounding in the property list, `ROUND='COMPATIBLE'` in the zone table and
//! previous-model block) and the derived arithmetic. #1024.
//!
//! The bundle comes from `SPYRES_HISTORIES_DIR` or the fetched copy beside
//! the data directory; the test fails when it is missing unless
//! `SPYRES_REQUIRE_ZERO_SKIPS` is opted out.

use std::path::{Path, PathBuf};

use spyres_math::str_to_double;
use spyres_star::io::model_io::{write_mod_data, ModWriteData};

const BIT_FOR_2MODELS: u32 = 2;
const BIT_FOR_VELOCITY: u32 = 3;
const BIT_FOR_ROTATION: u32 = 4;
const BIT_FOR_MLT_VC: u32 = 5;
const BIT_FOR_RSP2: u32 = 6;
const BIT_FOR_RTI: u32 = 7;
const BIT_FOR_U: u32 = 9;
const BIT_FOR_RSP: u32 = 15;

fn histories_root() -> Option<PathBuf> {
    if let Some(v) =
        std::env::var_os("SPYRES_HISTORIES_DIR").filter(|v| !v.is_empty())
    {
        let root = PathBuf::from(v);
        assert!(
            root.join("runs").is_dir(),
            "SPYRES_HISTORIES_DIR `{}` has no runs/",
            root.display()
        );
        return Some(root);
    }
    let data = spyres_utils::resolve_spyres_data_dir();
    let root = data.parent().map_or_else(
        || PathBuf::from("mesa_histories"),
        |p| p.join("mesa_histories"),
    );
    if root.join("runs").is_dir() {
        return Some(root);
    }
    assert!(
        !spyres_utils::require_zero_skips_enabled(),
        "the mesa_histories bundle is missing (set SPYRES_HISTORIES_DIR, run \
         `spyres data fetch --include-test-inputs`, or set \
         SPYRES_REQUIRE_ZERO_SKIPS=0 locally); #1024"
    );
    eprintln!(
        "NOT RUN (SPYRES_REQUIRE_ZERO_SKIPS opted out): no mesa_histories"
    );
    None
}

fn collect_mods(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = rd.filter_map(Result::ok).collect();
    entries.sort_by_key(std::fs::DirEntry::path);
    for e in entries {
        let p = e.path();
        if p.is_dir() {
            collect_mods(&p, out);
        } else if p.extension().is_some_and(|x| x == "mod") {
            out.push(p);
        }
    }
}

fn num(tok: &str) -> f64 {
    str_to_double(tok).unwrap_or_else(|e| panic!("bad number `{tok}`: {e}"))
}

/// Values after the 32-character key of a property line.
fn prop_values(line: &str) -> (String, Vec<String>) {
    let key = line.get(..32).unwrap_or(line).trim().to_string();
    let rest = line.get(32..).unwrap_or("");
    (key, rest.split_whitespace().map(str::to_string).collect())
}

struct Parsed {
    file_type: u32,
    props: Vec<(String, Vec<String>)>,
    col_names: Vec<String>,
    rows: Vec<Vec<f64>>,
    prev: Option<(i64, f64, f64, f64)>,
}

fn parse(text: &str) -> Parsed {
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0;
    while lines[i].starts_with('!') {
        i += 1;
    }
    let file_type: u32 = lines[i]
        .split_whitespace()
        .next()
        .and_then(|t| t.parse().ok())
        .expect("file_type");
    i += 2;
    let mut props = Vec::new();
    while !lines[i].trim().is_empty() {
        props.push(prop_values(lines[i]));
        i += 1;
    }
    i += 1;
    let col_names: Vec<String> =
        lines[i].split_whitespace().map(str::to_string).collect();
    i += 1;
    let mut rows = Vec::new();
    while i < lines.len() && !lines[i].trim().is_empty() {
        let toks: Vec<f64> =
            lines[i].split_whitespace().skip(1).map(num).collect();
        rows.push(toks);
        i += 1;
    }
    let mut prev = None;
    if file_type & (1 << BIT_FOR_2MODELS) != 0 {
        let find = |key: &str| -> Vec<String> {
            lines[i..]
                .iter()
                .find(|l| l.get(..32).is_some_and(|k| k.trim() == key))
                .map_or_else(|| panic!("missing `{key}`"), |l| prop_values(l).1)
        };
        let nz_old: i64 = find("previous n_shells")[0].parse().expect("int");
        prev = Some((
            nz_old,
            num(&find("previous mass (grams)")[0]),
            num(&find("timestep (seconds)")[0]),
            num(&find("dt_next (seconds)")[0]),
        ));
    }
    Parsed {
        file_type,
        props,
        col_names,
        rows,
        prev,
    }
}

fn check_one(path: &Path, text: &str) -> Result<(), String> {
    let p = parse(text);
    let get = |key: &str| p.props.iter().find(|(k, _)| k == key);
    let f =
        |key: &str, default: f64| get(key).map_or(default, |(_, v)| num(&v[0]));
    let int = |key: &str| -> i64 {
        get(key).and_then(|(_, v)| v[0].parse().ok()).unwrap_or(0)
    };
    let s = |key: &str| -> String {
        get(key).map_or_else(String::new, |(_, v)| {
            v.join(" ").trim_matches('\'').to_string()
        })
    };
    let species = usize::try_from(int("species")).expect("species");
    let nz = p.rows.len();
    let ncol = p.col_names.len();
    let iso_names: Vec<String> = p.col_names[ncol - species..].to_vec();
    let n_pre = ncol - species;
    // lnd, lnT, lnR, then the selected columns.
    let pre_cols: Vec<Vec<f64>> = (0..n_pre)
        .map(|j| p.rows.iter().map(|r| r[j]).collect())
        .collect();
    let xa: Vec<f64> = p
        .rows
        .iter()
        .flat_map(|r| r[n_pre..].iter().copied())
        .collect();
    let cols: Vec<(&str, &[f64])> = p.col_names[3..n_pre]
        .iter()
        .zip(pre_cols[3..].iter())
        .map(|(n, c)| (n.as_str(), c.as_slice()))
        .collect();
    let (m_center, xmstar) = get("xmstar")
        .map_or((0.0, 0.0), |(_, v)| (num(&v[v.len() - 1]), num(&v[0])));
    let bit = |b: u32| p.file_type & (1 << b) != 0;
    let version = s("version_number");
    let net = s("net_name");
    let d = ModWriteData {
        version_number: &version,
        star_mass: f("M/Msun", 0.0),
        model_number: int("model_number"),
        star_age: f("star_age", 0.0),
        initial_z: f("initial_z", 0.0),
        net_name: &net,
        iso_names: &iso_names,
        m_center,
        xmstar,
        r_center: f("R_center", 0.0),
        v_center: f("v_center", 0.0),
        l_center: f("L_center", 0.0),
        tau_factor: f("tau_factor", 1.0),
        tsurf_factor: f("Tsurf_factor", 1.0),
        opacity_factor: f("opacity_factor", 1.0),
        crystal_core_boundary_mass: f("crystal_core_boundary_mass", 0.0),
        teff: f("Teff", 0.0),
        powers: [
            f("power_nuc_burn", 0.0),
            f("power_h_burn", 0.0),
            f("power_he_burn", 0.0),
            f("power_z_burn", 0.0),
            f("power_photo", 0.0),
        ],
        total_energy: f("total_energy", 0.0),
        cumulative_energy_error: f("cumulative_energy_error", 0.0),
        num_retries: int("num_retries"),
        rti_flag: bit(BIT_FOR_RTI),
        v_flag: bit(BIT_FOR_VELOCITY),
        u_flag: bit(BIT_FOR_U),
        rotation_flag: bit(BIT_FOR_ROTATION),
        rsp_flag: bit(BIT_FOR_RSP),
        rsp2_flag: bit(BIT_FOR_RSP2),
        write_mlt_vc: bit(BIT_FOR_MLT_VC),
        prev: p.prev,
        cols,
        lnd: &pre_cols[0],
        ln_t: &pre_cols[1],
        ln_r: &pre_cols[2],
        xa: &xa,
        nz,
    };
    let written = write_mod_data(&d).map_err(|e| format!("{e:?}"))?;
    if written == text {
        return Ok(());
    }
    let (wl, tl): (Vec<&str>, Vec<&str>) =
        (written.lines().collect(), text.lines().collect());
    let first = wl
        .iter()
        .zip(&tl)
        .position(|(a, b)| a != b)
        .unwrap_or(wl.len().min(tl.len()));
    Err(format!(
        "{}: first differing line {}:\n  MESA:   {:?}\n  SPYRES: {:?}",
        path.display(),
        first + 1,
        tl.get(first),
        wl.get(first)
    ))
}

#[test]
fn write_model_reproduces_every_mesa_26_4_1_written_mod_byte_for_byte() {
    let Some(root) = histories_root() else {
        return;
    };
    let mut mods = Vec::new();
    collect_mods(&root.join("runs"), &mut mods);
    let mut checked = 0_usize;
    let mut failures = Vec::new();
    for path in &mods {
        let bytes = std::fs::read(path).expect("read .mod");
        let Ok(text) = String::from_utf8(bytes) else {
            continue;
        };
        if !text.contains("version_number   'r26.4.1'") {
            continue;
        }
        checked += 1;
        if let Err(e) = check_one(path, &text) {
            failures.push(e);
        }
    }
    assert!(checked > 0, "no MESA 26.4.1-written .mod files found");
    assert!(
        failures.is_empty(),
        "{} of {checked} MESA-written .mod files differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
    eprintln!(
        "{checked} MESA 26.4.1-written .mod files reproduced byte for byte"
    );
}
