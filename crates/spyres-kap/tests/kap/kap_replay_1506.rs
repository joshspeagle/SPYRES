// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact replay verification of `kap_get` and
//! `kap_get_elect_cond_opacity` against real MESA `26.4.1` captures
//! (`#1506`).

use std::collections::HashMap;

use spyres_kap::{
    kap_get, kap_get_elect_cond_opacity, loader::kap_tables, KapCoOption,
    KapConfig, KapError, KapLowTOption, KapOption, NUM_KAP_FRACS,
};

struct ParsedKapConfig {
    cfg: KapConfig,
    compton_t_hi: f64,
    compton_r_lo: f64,
}

#[derive(Default)]
struct CoverageStats {
    t_hi_compton: usize,
    type2_x_ramp: usize,
}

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
        assert!(map.insert(k, v).is_none(), "duplicate CONFIG key `{k}`");
    }
    map
}

fn take_cfg<'a>(m: &mut HashMap<&'a str, &'a str>, k: &str) -> &'a str {
    m.remove(k)
        .unwrap_or_else(|| panic!("missing CONFIG key `{k}`"))
}

fn take_cfg_bool<'a>(m: &mut HashMap<&'a str, &'a str>, k: &str) -> bool {
    match take_cfg(m, k) {
        "T" => true,
        "F" => false,
        other => panic!("invalid logical `{k}={other}`"),
    }
}

fn take_cfg_str<'a>(m: &mut HashMap<&'a str, &'a str>, k: &str) -> String {
    let raw = take_cfg(m, k);
    let inner = raw
        .strip_prefix('\'')
        .and_then(|s| s.strip_suffix('\''))
        .unwrap_or_else(|| panic!("unquoted `{k}={raw}`"));
    inner.replace('~', " ").trim().to_string()
}

fn parse_kap_config(tokens: &[&str]) -> ParsedKapConfig {
    let mut m = parse_kv_map(tokens);
    for flag in [
        "use_other_elect_cond_opacity",
        "use_other_compton_opacity",
        "use_other_radiative_opacity",
    ] {
        assert!(
            !take_cfg_bool(&mut m, flag),
            "kap_replay_1506 cannot replay enabled hook `{flag}`"
        );
    }
    let _ = take_cfg_bool(&mut m, "show_info");
    let _ = take_cfg_bool(&mut m, "dbg");
    let compton_t_hi =
        parse_real_bits(take_cfg(&mut m, "logT_Compton_blend_hi"));
    let compton_r_lo =
        parse_real_bits(take_cfg(&mut m, "logR_Compton_blend_lo"));

    let mut cfg = KapConfig {
        zbase: parse_real_bits(take_cfg(&mut m, "Zbase")),
        kap_option: KapOption::from_prefix(&take_cfg_str(&mut m, "kap_option"))
            .unwrap(),
        kap_co_option: KapCoOption::from_prefix(&take_cfg_str(
            &mut m,
            "kap_CO_option",
        ))
        .unwrap(),
        kap_low_t_option: KapLowTOption::from_prefix(&take_cfg_str(
            &mut m,
            "kap_lowT_option",
        ))
        .unwrap(),
        aesopus_filename: take_cfg_str(&mut m, "aesopus_filename"),
        kap_blend_log_t_upper_bdy: parse_real_bits(take_cfg(
            &mut m,
            "kap_blend_logT_upper_bdy",
        )),
        kap_blend_log_t_lower_bdy: parse_real_bits(take_cfg(
            &mut m,
            "kap_blend_logT_lower_bdy",
        )),
        cubic_interpolation_in_x: take_cfg_bool(
            &mut m,
            "cubic_interpolation_in_X",
        ),
        cubic_interpolation_in_z: take_cfg_bool(
            &mut m,
            "cubic_interpolation_in_Z",
        ),
        include_electron_conduction: take_cfg_bool(
            &mut m,
            "include_electron_conduction",
        ),
        use_blouin_conductive_opacities: take_cfg_bool(
            &mut m,
            "use_blouin_conductive_opacities",
        ),
        use_zbase_for_type1: take_cfg_bool(&mut m, "use_Zbase_for_Type1"),
        use_type2_opacities: take_cfg_bool(&mut m, "use_Type2_opacities"),
        kap_type2_full_off_x: parse_real_bits(take_cfg(
            &mut m,
            "kap_Type2_full_off_X",
        )),
        kap_type2_full_on_x: parse_real_bits(take_cfg(
            &mut m,
            "kap_Type2_full_on_X",
        )),
        kap_type2_full_off_dz: parse_real_bits(take_cfg(
            &mut m,
            "kap_Type2_full_off_dZ",
        )),
        kap_type2_full_on_dz: parse_real_bits(take_cfg(
            &mut m,
            "kap_Type2_full_on_dZ",
        )),
        ..KapConfig::default()
    };
    for i in 0..10 {
        let rk = format!("kap_ctrl({})", i + 1);
        let ik = format!("kap_integer_ctrl({})", i + 1);
        let lk = format!("kap_logical_ctrl({})", i + 1);
        let sk = format!("kap_character_ctrl({})", i + 1);
        cfg.kap_ctrl[i] = parse_real_bits(take_cfg(&mut m, rk.as_str()));
        cfg.kap_integer_ctrl[i] =
            take_cfg(&mut m, ik.as_str()).parse().unwrap();
        cfg.kap_logical_ctrl[i] = take_cfg_bool(&mut m, lk.as_str());
        cfg.kap_character_ctrl[i] = take_cfg_str(&mut m, sk.as_str());
    }
    assert_eq!(m, HashMap::new(), "unknown CONFIG KAP keys");

    let (flex_t_hi, flex_r_lo) =
        kap_tables().unwrap().compton_blend_bounds(&cfg).unwrap();
    assert_eq!(flex_t_hi.to_bits(), compton_t_hi.to_bits());
    assert_eq!(flex_r_lo.to_bits(), compton_r_lo.to_bits());

    ParsedKapConfig {
        cfg,
        compton_t_hi,
        compton_r_lo,
    }
}

fn parse_kap_ec_config(tokens: &[&str]) -> KapConfig {
    let mut m = parse_kv_map(tokens);
    let cfg = KapConfig {
        use_blouin_conductive_opacities: take_cfg_bool(
            &mut m,
            "use_blouin_conductive_opacities",
        ),
        ..KapConfig::default()
    };
    assert_eq!(m, HashMap::new(), "unknown CONFIG KAP_EC keys");
    cfg
}

fn load_repo_text(rel: &str) -> String {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("workspace root");
    std::fs::read_to_string(root.join(rel))
        .unwrap_or_else(|e| panic!("failed reading {rel}: {e}"))
}

const fn is_eval_kap_error(err: &KapError) -> bool {
    matches!(
        err,
        KapError::OutOfBounds(_)
            | KapError::InvalidComposition(_)
            | KapError::NumericalFailure(_)
    )
}

fn check_kap_record(
    line_no: usize,
    parsed_cfg: &ParsedKapConfig,
    toks: &[&str],
    stats: &mut CoverageStats,
) {
    let cfg = &parsed_cfg.cfg;
    let _ = parsed_cfg.compton_r_lo;
    let chem_id = parse_int_vec(toks[6]);
    let xa = parse_real_vec(toks[7]);
    assert_eq!(chem_id.len(), xa.len(), "line {line_no}: species mismatch");
    let log_rho = parse_real_bits(toks[8]);
    let log_t = parse_real_bits(toks[9]);
    let lnfree_e = parse_real_bits(toks[10]);
    let d_lnfree_e_dln_rho = parse_real_bits(toks[11]);
    let d_lnfree_e_dln_t = parse_real_bits(toks[12]);
    let eta = parse_real_bits(toks[13]);
    let d_eta_dln_rho = parse_real_bits(toks[14]);
    let d_eta_dln_t = parse_real_bits(toks[15]);
    let mesa_fracs = parse_real_vec(toks[16]);
    assert_eq!(
        mesa_fracs.len(),
        NUM_KAP_FRACS,
        "line {line_no}: unexpected kap_fracs length"
    );
    let mesa_kap = parse_real_bits(toks[17]);
    let mesa_d_rho = parse_real_bits(toks[18]);
    let mesa_d_t = parse_real_bits(toks[19]);
    let mesa_dxa = parse_real_vec(toks[20]);
    assert_eq!(
        mesa_dxa.len(),
        xa.len(),
        "line {line_no}: unexpected dlnkap_dxa length"
    );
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
        let Err(err) = res else {
            panic!(
                "line {line_no}: MESA returned ierr={mesa_ierr} but SPYRES succeeded"
            );
        };
        assert!(
            is_eval_kap_error(&err),
            "line {line_no}: MESA ierr={mesa_ierr} expected eval KapError, got {err}"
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
    if log_t >= parsed_cfg.compton_t_hi
        && out.kap_fracs[3].to_bits() == 1.0_f64.to_bits()
    {
        stats.t_hi_compton += 1;
    }
    let x_h: f64 = chem_id
        .iter()
        .zip(&xa)
        .filter(|&(&cid, _)| cid == 2 || cid == 3)
        .map(|(_, &x)| x)
        .sum();
    if cfg.use_type2_opacities
        && cfg.kap_type2_full_on_x < x_h
        && x_h < cfg.kap_type2_full_off_x
        && 0.0 < out.kap_fracs[2]
        && out.kap_fracs[2] < 1.0
    {
        stats.type2_x_ramp += 1;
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
    let mut kap_cfg: Option<ParsedKapConfig> = None;
    let mut kap_ec_cfg: Option<KapConfig> = None;
    let mut kap_rows = 0_usize;
    let mut kap_ec_rows = 0_usize;
    let mut stats = CoverageStats::default();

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
            let parsed_cfg = kap_cfg.as_ref().expect("KAP before CONFIG KAP");
            check_kap_record(line_no, parsed_cfg, &toks, &mut stats);
            kap_rows += 1;
        } else if toks[0] == "KAP_EC" {
            let cfg = kap_ec_cfg.as_ref().expect("KAP_EC before CONFIG KAP_EC");
            check_kap_ec_record(line_no, cfg, &toks);
            kap_ec_rows += 1;
        } else {
            panic!("line {line_no}: unexpected record family `{}`", toks[0]);
        }
    }
    assert_eq!(kap_rows, 59);
    assert_eq!(kap_ec_rows, 5);
    assert!(stats.t_hi_compton >= 1);
    assert!(stats.type2_x_ramp >= 1);
}
