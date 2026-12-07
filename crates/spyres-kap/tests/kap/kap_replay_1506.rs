// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact replay verification of `kap_get` and
//! `kap_get_elect_cond_opacity` against real MESA `26.4.1` captures
//! (`#1506`).

use std::collections::HashMap;

use spyres_kap::{
    kap_get, kap_get_elect_cond_opacity, KapCoOption, KapConfig, KapLowTOption,
    KapOption,
};

fn parse_real_bits(tok: &str) -> f64 {
    let bits = u64::from_str_radix(tok, 16)
        .unwrap_or_else(|e| panic!("invalid hex real `{tok}`: {e}"));
    f64::from_bits(bits)
}

fn parse_real_vec(tok: &str) -> Vec<f64> {
    tok.split(',').map(parse_real_bits).collect()
}

fn parse_int_vec(tok: &str) -> Vec<usize> {
    tok.split(',')
        .map(|s| s.parse::<usize>().expect("valid species id"))
        .collect()
}

fn parse_kv_map<'a>(tokens: &[&'a str]) -> HashMap<&'a str, &'a str> {
    let mut map = HashMap::with_capacity(tokens.len());
    for &tok in tokens {
        let (k, v) = tok
            .split_once('=')
            .unwrap_or_else(|| panic!("invalid CONFIG token `{tok}`"));
        map.insert(k, v);
    }
    map
}

fn parse_cfg_bool(m: &HashMap<&str, &str>, k: &str) -> bool {
    match *m.get(k).unwrap_or_else(|| panic!("missing `{k}`")) {
        "T" => true,
        "F" => false,
        other => panic!("invalid logical `{k}={other}`"),
    }
}

fn parse_cfg_str(m: &HashMap<&str, &str>, k: &str) -> String {
    let raw = *m.get(k).unwrap_or_else(|| panic!("missing `{k}`"));
    let inner = raw
        .strip_prefix('\'')
        .and_then(|s| s.strip_suffix('\''))
        .unwrap_or_else(|| panic!("unquoted `{k}={raw}`"));
    inner.replace('~', " ").trim().to_string()
}

fn parse_kap_config(tokens: &[&str]) -> KapConfig {
    let m = parse_kv_map(tokens);
    for flag in [
        "use_other_elect_cond_opacity",
        "use_other_compton_opacity",
        "use_other_radiative_opacity",
    ] {
        assert!(
            !parse_cfg_bool(&m, flag),
            "kap_replay_1506 cannot replay enabled hook `{flag}`"
        );
    }
    let mut cfg = KapConfig {
        zbase: parse_real_bits(m["Zbase"]),
        kap_option: KapOption::from_prefix(&parse_cfg_str(&m, "kap_option"))
            .unwrap(),
        kap_co_option: KapCoOption::from_prefix(&parse_cfg_str(
            &m,
            "kap_CO_option",
        ))
        .unwrap(),
        kap_low_t_option: KapLowTOption::from_prefix(&parse_cfg_str(
            &m,
            "kap_lowT_option",
        ))
        .unwrap(),
        aesopus_filename: parse_cfg_str(&m, "aesopus_filename"),
        kap_blend_log_t_upper_bdy: parse_real_bits(
            m["kap_blend_logT_upper_bdy"],
        ),
        kap_blend_log_t_lower_bdy: parse_real_bits(
            m["kap_blend_logT_lower_bdy"],
        ),
        cubic_interpolation_in_x: parse_cfg_bool(
            &m,
            "cubic_interpolation_in_X",
        ),
        cubic_interpolation_in_z: parse_cfg_bool(
            &m,
            "cubic_interpolation_in_Z",
        ),
        include_electron_conduction: parse_cfg_bool(
            &m,
            "include_electron_conduction",
        ),
        use_blouin_conductive_opacities: parse_cfg_bool(
            &m,
            "use_blouin_conductive_opacities",
        ),
        use_zbase_for_type1: parse_cfg_bool(&m, "use_Zbase_for_Type1"),
        use_type2_opacities: parse_cfg_bool(&m, "use_Type2_opacities"),
        kap_type2_full_off_x: parse_real_bits(m["kap_Type2_full_off_X"]),
        kap_type2_full_on_x: parse_real_bits(m["kap_Type2_full_on_X"]),
        kap_type2_full_off_dz: parse_real_bits(m["kap_Type2_full_off_dZ"]),
        kap_type2_full_on_dz: parse_real_bits(m["kap_Type2_full_on_dZ"]),
        ..KapConfig::default()
    };
    for i in 0..10 {
        let rk = format!("kap_ctrl({})", i + 1);
        let ik = format!("kap_integer_ctrl({})", i + 1);
        let lk = format!("kap_logical_ctrl({})", i + 1);
        let sk = format!("kap_character_ctrl({})", i + 1);
        cfg.kap_ctrl[i] = parse_real_bits(m[rk.as_str()]);
        cfg.kap_integer_ctrl[i] = m[ik.as_str()].parse().unwrap();
        cfg.kap_logical_ctrl[i] = parse_cfg_bool(&m, lk.as_str());
        cfg.kap_character_ctrl[i] = parse_cfg_str(&m, sk.as_str());
    }
    cfg
}

fn parse_kap_ec_config(tokens: &[&str]) -> KapConfig {
    let m = parse_kv_map(tokens);
    KapConfig {
        use_blouin_conductive_opacities: parse_cfg_bool(
            &m,
            "use_blouin_conductive_opacities",
        ),
        ..KapConfig::default()
    }
}

fn load_repo_text(rel: &str) -> String {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("workspace root");
    std::fs::read_to_string(root.join(rel))
        .unwrap_or_else(|e| panic!("failed reading {rel}: {e}"))
}

fn check_kap_record(line_no: usize, cfg: &KapConfig, toks: &[&str]) {
    let chem_id = parse_int_vec(toks[6]);
    let xa = parse_real_vec(toks[7]);
    let log_rho = parse_real_bits(toks[8]);
    let log_t = parse_real_bits(toks[9]);
    let lnfree_e = parse_real_bits(toks[10]);
    let d_lnfree_e_dln_rho = parse_real_bits(toks[11]);
    let d_lnfree_e_dln_t = parse_real_bits(toks[12]);
    let eta = parse_real_bits(toks[13]);
    let d_eta_dln_rho = parse_real_bits(toks[14]);
    let d_eta_dln_t = parse_real_bits(toks[15]);
    let mesa_fracs = parse_real_vec(toks[16]);
    let mesa_kap = parse_real_bits(toks[17]);
    let mesa_d_rho = parse_real_bits(toks[18]);
    let mesa_d_t = parse_real_bits(toks[19]);
    let mesa_dxa = parse_real_vec(toks[20]);
    let mesa_ierr: i64 = toks[21].parse().unwrap();

    let res = kap_get(
        cfg,
        &chem_id,
        &xa,
        log_rho,
        log_t,
        lnfree_e,
        d_lnfree_e_dln_rho,
        d_lnfree_e_dln_t,
        eta,
        d_eta_dln_rho,
        d_eta_dln_t,
    );
    if mesa_ierr != 0 {
        assert!(
            res.is_err(),
            "line {line_no}: MESA returned ierr={mesa_ierr} but SPYRES succeeded"
        );
        return;
    }
    let out = res.unwrap_or_else(|e| {
        panic!("line {line_no}: unexpected kap_get error: {e}")
    });
    assert_eq!(out.kap.to_bits(), mesa_kap.to_bits());
    assert_eq!(out.dlnkap_dln_rho.to_bits(), mesa_d_rho.to_bits());
    assert_eq!(out.dlnkap_dln_t.to_bits(), mesa_d_t.to_bits());
    for (i, (&got, &want)) in out.kap_fracs.iter().zip(&mesa_fracs).enumerate()
    {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "line {line_no}: kap_fracs[{i}]"
        );
    }
    for (i, &want) in mesa_dxa.iter().enumerate() {
        assert_eq!(
            0.0_f64.to_bits(),
            want.to_bits(),
            "line {line_no}: dlnkap_dxa[{i}]"
        );
    }
}

fn check_kap_ec_record(line_no: usize, cfg: &KapConfig, toks: &[&str]) {
    let zbar = parse_real_bits(toks[6]);
    let log_rho = parse_real_bits(toks[7]);
    let log_t = parse_real_bits(toks[8]);
    let mesa_kap = parse_real_bits(toks[9]);
    let mesa_d_rho = parse_real_bits(toks[10]);
    let mesa_d_t = parse_real_bits(toks[11]);
    let mesa_ierr: i64 = toks[12].parse().unwrap();

    assert_eq!(mesa_ierr, 0);
    let (kap, dln_rho, dln_t) =
        kap_get_elect_cond_opacity(cfg, zbar, log_rho, log_t).unwrap_or_else(
            |e| panic!("line {line_no}: kap_get_elect_cond_opacity: {e}"),
        );
    assert_eq!(kap.to_bits(), mesa_kap.to_bits());
    assert_eq!(dln_rho.to_bits(), mesa_d_rho.to_bits());
    assert_eq!(dln_t.to_bits(), mesa_d_t.to_bits());
}

#[test]
fn kap_replay_1506_sample_matches_mesa_bit_for_bit() {
    let sample = load_repo_text(
        "crates/spyres-replay/tests/data/kap_regimes_sample.replay",
    );
    let mut kap_cfg: Option<KapConfig> = None;
    let mut kap_ec_cfg: Option<KapConfig> = None;
    let mut kap_rows = 0_usize;
    let mut kap_ec_rows = 0_usize;

    for (line_idx, raw) in sample.lines().enumerate() {
        let line_no = line_idx + 1;
        if raw.is_empty()
            || raw.starts_with('#')
            || raw == "RUN"
            || raw.starts_with("SCHEMA ")
        {
            continue;
        }
        let toks: Vec<&str> = raw.split_whitespace().collect();
        if raw.starts_with("CONFIG KAP ") {
            kap_cfg = Some(parse_kap_config(&toks[2..]));
            continue;
        }
        if raw.starts_with("CONFIG KAP_EC ") {
            kap_ec_cfg = Some(parse_kap_ec_config(&toks[2..]));
            continue;
        }
        if toks[0] == "KAP" {
            let cfg = kap_cfg.as_ref().expect("KAP before CONFIG KAP");
            check_kap_record(line_no, cfg, &toks);
            kap_rows += 1;
        } else if toks[0] == "KAP_EC" {
            let cfg = kap_ec_cfg.as_ref().expect("KAP_EC before CONFIG KAP_EC");
            check_kap_ec_record(line_no, cfg, &toks);
            kap_ec_rows += 1;
        } else {
            panic!("line {line_no}: unexpected record family `{}`", toks[0]);
        }
    }
    assert_eq!(kap_rows, 63);
    assert_eq!(kap_ec_rows, 5);
}
