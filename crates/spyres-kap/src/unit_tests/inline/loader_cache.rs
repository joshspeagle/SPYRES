use super::{compute_kap_source_sha256, kap_source_relpaths};
use crate::types::KapError;
use std::fs;

const SAMPLE_FCN: &str = "\
Z            fC1      fC2      fC3      fC4      fC5      fC6      fC7      fN1      fN2      fN3
0.04000      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.02000      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.01000      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00800      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00600      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00500      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00400      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00300      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00200      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00100      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00030      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00010      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00003      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00001      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
";

#[test]
fn test_kap_source_sha256_covers_every_table_file() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_kap_src_sha_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    fs::write(dir.join("kR_Z_fCN.data"), SAMPLE_FCN).expect("write fcn");

    let rels = kap_source_relpaths(&dir).expect("relpaths");
    assert_eq!(rels.len(), 1150);

    for (i, rel) in rels.iter().enumerate() {
        if rel != "kR_Z_fCN.data" {
            fs::write(dir.join(rel), format!("payload_{i}\n"))
                .expect("write data");
        }
    }
    let aes = dir.join("aesopus_section.bin");
    fs::write(&aes, [0_u8; 48]).expect("write aesopus");

    let base_sha = compute_kap_source_sha256(&dir, &aes).expect("base sha256");
    assert_eq!(
        compute_kap_source_sha256(&dir, &aes).expect("repeat sha256"),
        base_sha
    );

    // Mutating any non-sentinel fixed, Freedman11, CO, kapCN, or AESOPUS file
    // must change the composite source digest.
    for target in [
        "a09_z0.02_x0.7.data",
        "lowT_Freedman11_z0.02.data",
        "a09_co_z0.02_x0.7.data",
        "kR_Z2E-2.data",
    ] {
        let p = dir.join(target);
        let orig = fs::read(&p).expect("read orig");
        fs::write(&p, b"mutated_table_payload\n").expect("mutate");
        let mutated_sha =
            compute_kap_source_sha256(&dir, &aes).expect("mutated sha256");
        assert_ne!(mutated_sha, base_sha, "{target} mutation missed");
        fs::write(&p, orig).expect("restore");
    }
    fs::write(&aes, [1_u8; 48]).expect("mutate aes");
    assert_ne!(
        compute_kap_source_sha256(&dir, &aes).expect("aes sha"),
        base_sha
    );

    // Deleting a non-sentinel file must fail loudly
    fs::remove_file(dir.join("OP_gs98_z0.01_x0.5.data")).expect("rm");
    assert!(matches!(
        compute_kap_source_sha256(&dir, &aes),
        Err(KapError::TableIo(_))
    ));

    let _ = fs::remove_dir_all(&dir);
}
