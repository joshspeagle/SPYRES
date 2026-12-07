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

#[test]
fn kap_regimes_sample_replays_bit_identically() {
    assert_replay_ok(KAP_SAMPLE, &[("KAP", 63), ("KAP_EC", 5)]);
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
    assert_eq!(kap.calls, 63);
    assert_eq!(kap.identical, 62);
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
