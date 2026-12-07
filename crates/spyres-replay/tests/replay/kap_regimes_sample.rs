// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact replay test of multi-regime MESA `KAP` and `KAP_EC` calls
//! (`#1506`).

use std::io::Cursor;

const KAP_SAMPLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/kap_regimes_sample.replay"
));

fn assert_replay_ok(text: &str, expected: &[(&str, usize)]) {
    let summary = spyres_replay::replay(Cursor::new(text)).unwrap();
    assert!(
        summary.unimplemented_families.is_empty(),
        "unimplemented families: {:?}",
        summary.unimplemented_families
    );
    assert_eq!(summary.families.len(), expected.len());
    for &(family, count) in expected {
        let fam = summary
            .families
            .get(family)
            .unwrap_or_else(|| panic!("missing family {family}"));
        assert_eq!(
            (fam.calls, fam.identical),
            (count, count),
            "{family}: first diff {:?}, not_replayed {:?}",
            fam.first,
            fam.not_replayed
        );
        assert_eq!(fam.not_replayed, Vec::<String>::new());
    }
    assert!(summary.all_identical());
}

fn parse_real_bits(tok: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(tok, 16).unwrap())
}

fn assert_sample_covers_b2_branches(text: &str) {
    let lines: Vec<&str> = text.lines().collect();
    let mut cfg_count = 0_usize;
    let mut log_t_hi = f64::NAN;
    let mut full_on_x = f64::NAN;
    let mut full_off_x = f64::NAN;
    let mut type2_on = false;
    let mut t_hi_compton_hits = 0_usize;
    let mut type2_x_ramp_hits = 0_usize;

    for (idx, &ln) in lines.iter().enumerate() {
        if ln.starts_with("CONFIG ") {
            cfg_count += 1;
            assert!(
                idx > 0 && lines[idx - 1].starts_with("# case: "),
                "CONFIG at line {} missing `# case:` provenance line",
                idx + 1
            );
            if ln.starts_with("CONFIG KAP ") {
                for tok in ln.split_whitespace().skip(2) {
                    let (k, v) = tok.split_once('=').unwrap();
                    match k {
                        "logT_Compton_blend_hi" => {
                            log_t_hi = parse_real_bits(v);
                        }
                        "kap_Type2_full_on_X" => full_on_x = parse_real_bits(v),
                        "kap_Type2_full_off_X" => {
                            full_off_x = parse_real_bits(v);
                        }
                        "use_Type2_opacities" => type2_on = v == "T",
                        _ => {}
                    }
                }
            }
        } else if ln.starts_with("KAP ") {
            let toks: Vec<&str> = ln.split_whitespace().collect();
            let cids: Vec<usize> =
                toks[6].split(',').map(|s| s.parse().unwrap()).collect();
            let xa: Vec<f64> =
                toks[7].split(',').map(parse_real_bits).collect();
            let log_t = parse_real_bits(toks[9]);
            let fracs: Vec<f64> =
                toks[16].split(',').map(parse_real_bits).collect();
            if log_t >= log_t_hi && fracs[3].to_bits() == 1.0_f64.to_bits() {
                t_hi_compton_hits += 1;
            }
            let x_h: f64 = cids
                .iter()
                .zip(&xa)
                .filter(|&(&cid, _)| cid == 2 || cid == 3)
                .map(|(_, &x)| x)
                .sum();
            if type2_on
                && full_on_x < x_h
                && x_h < full_off_x
                && 0.0 < fracs[2]
                && fracs[2] < 1.0
            {
                type2_x_ramp_hits += 1;
            }
        }
    }
    assert_eq!(cfg_count, 15);
    assert!(t_hi_compton_hits >= 1);
    assert!(type2_x_ramp_hits >= 1);
}

#[test]
fn kap_regimes_sample_replays_bit_identically() {
    assert_replay_ok(KAP_SAMPLE, &[("KAP", 59), ("KAP_EC", 5)]);
    assert_sample_covers_b2_branches(KAP_SAMPLE);
}

#[test]
fn flipped_kap_output_bit_is_reported() {
    let mut lines: Vec<String> =
        KAP_SAMPLE.lines().map(str::to_string).collect();
    let idx = lines
        .iter()
        .position(|l| l.starts_with("KAP "))
        .expect("sample has KAP record");
    let mut toks: Vec<String> =
        lines[idx].split_whitespace().map(str::to_string).collect();
    // Schema token 17 (`out_kap`) is the scalar opacity immediately after `out_kap_fracs` (`toks[16]`).
    let bits = u64::from_str_radix(&toks[17], 16).unwrap();
    toks[17] = format!("{:016X}", bits ^ 1);
    lines[idx] = toks.join(" ");
    let mut mutated = lines.join("\n");
    mutated.push('\n');

    let summary = spyres_replay::replay(Cursor::new(mutated)).unwrap();
    assert!(!summary.all_identical());
    let kap = &summary.families["KAP"];
    assert_eq!(kap.calls, 59);
    assert_eq!(kap.identical, 58);
    let (_, diff) = kap.first.as_ref().unwrap();
    assert_eq!(diff.mismatches.len(), 1);
    assert_eq!(diff.mismatches[0].field, "out_kap");
}

#[test]
fn flipped_kap_ec_output_bit_is_reported() {
    let mut lines: Vec<String> =
        KAP_SAMPLE.lines().map(str::to_string).collect();
    let idx = lines
        .iter()
        .position(|l| l.starts_with("KAP_EC "))
        .expect("sample has KAP_EC record");
    let mut toks: Vec<String> =
        lines[idx].split_whitespace().map(str::to_string).collect();
    // Schema token 9 (`out_kap`) in `KAP_EC`.
    let bits = u64::from_str_radix(&toks[9], 16).unwrap();
    toks[9] = format!("{:016X}", bits ^ 1);
    lines[idx] = toks.join(" ");
    let mut mutated = lines.join("\n");
    mutated.push('\n');

    let summary = spyres_replay::replay(Cursor::new(mutated)).unwrap();
    assert!(!summary.all_identical());
    let ec = &summary.families["KAP_EC"];
    assert_eq!(ec.calls, 5);
    assert_eq!(ec.identical, 4);
    let (_, diff) = ec.first.as_ref().unwrap();
    assert_eq!(diff.mismatches.len(), 1);
    assert_eq!(diff.mismatches[0].field, "out_kap");
}
