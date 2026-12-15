use super::parse_kap_tables;
use crate::types::KapError;

fn minimal_valid_fmkap001() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"FMKAP001");
    buf.extend_from_slice(&0_u32.to_le_bytes()); // num_fixed
    buf.extend_from_slice(&0_u32.to_le_bytes()); // num_co
                                                 // AESOPUS scalars (zsun, fco_ref, fc_ref, fn_ref) + grid (0, 0, 0)
    for v in [0.0134_f64, 0.0, 0.0, 0.0] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    // kapCN grid (0, 0, 0)
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf
}

#[test]
fn test_parse_kap_tables_rejects_truncation_trailing_and_accepts_ieee_nan() {
    let valid = minimal_valid_fmkap001();
    assert!(parse_kap_tables(&valid).is_ok());

    // Bad magic
    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    assert!(matches!(
        parse_kap_tables(&bad_magic),
        Err(KapError::TableIo(_))
    ));

    // Truncated payload
    for cut in [0_usize, 4, 8, valid.len() - 1] {
        assert!(matches!(
            parse_kap_tables(&valid[..cut]),
            Err(KapError::TableIo(_))
        ));
    }

    // Trailing bytes rejected
    let mut trailing = valid.clone();
    trailing.push(0xFF);
    let err = parse_kap_tables(&trailing)
        .err()
        .expect("trailing byte must fail");
    assert!(err.to_string().contains("trailing"), "got: {err}");

    // IEEE non-finite AESOPUS scalar in `FMKAP001` passes (`kap_aesopus.f90` has no load check).
    let mut nan_f64 = valid.clone();
    nan_f64[16..24].copy_from_slice(&f64::NAN.to_le_bytes());
    let parsed_nan = parse_kap_tables(&nan_f64)
        .expect("FMKAP001 must allow IEEE NaN scalars");
    assert!(parsed_nan.aesopus.zsun.is_nan());

    // Corrupted huge length prefix rejected without OOM panic
    let mut huge_len = b"FMKAP001".to_vec();
    huge_len.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        parse_kap_tables(&huge_len),
        Err(KapError::TableIo(_))
    ));

    // Corrupt grid tags fail closed across FMKAP001 and FMKAP002
    let mut bad_v1_fixed = b"FMKAP001".to_vec();
    bad_v1_fixed.extend_from_slice(&1_u32.to_le_bytes()); // num_fixed
    bad_v1_fixed.extend_from_slice(&4_u32.to_le_bytes()); // "gs98" len
    bad_v1_fixed.extend_from_slice(b"gs98");
    bad_v1_fixed.extend_from_slice(&1_u32.to_le_bytes()); // num_zs
    bad_v1_fixed.extend_from_slice(&0.02_f64.to_le_bytes());
    bad_v1_fixed.extend_from_slice(&1_u32.to_le_bytes()); // num_xs
    bad_v1_fixed.push(2_u8); // RawF64 tag forbidden in FMKAP001
    bad_v1_fixed.extend_from_slice(&0.7_f64.to_le_bytes());
    bad_v1_fixed.extend_from_slice(&0.02_f64.to_le_bytes());
    let err_v1 = parse_kap_tables(&bad_v1_fixed)
        .err()
        .expect("tag 2 in FMKAP001 must fail");
    assert!(err_v1.to_string().contains("tag 2"), "got: {err_v1}");

    let mut bad_v2_fixed = bad_v1_fixed;
    bad_v2_fixed[..8].copy_from_slice(b"FMKAP002");
    bad_v2_fixed[36] = 3_u8; // invalid tag 3 in FMKAP002
    let err_v2 = parse_kap_tables(&bad_v2_fixed)
        .err()
        .expect("tag 3 in FMKAP002 must fail");
    assert!(err_v2.to_string().contains("tag 3"), "got: {err_v2}");
}
