use crate::aesopus_h5::{
    aesopus_source_exists, load_aesopus_hdf5_bytes, resolve_aesopus_data,
};

#[test]
fn test_aesopus_h5_rejects_corrupt_or_missing_sources() {
    assert!(aesopus_source_exists("AESOPUS_AGSS09.h5"));
    assert!(!aesopus_source_exists(""));
    assert!(!aesopus_source_exists("AESOPUS_DOES_NOT_EXIST_XYZ.h5"));
    assert!(!aesopus_source_exists("/nonexistent/AESOPUS_AGSS09.h5"));
    assert!(resolve_aesopus_data("AESOPUS_DOES_NOT_EXIST_XYZ.h5").is_err());
    assert!(load_aesopus_hdf5_bytes(b"not an hdf5 payload").is_err());
}

fn push_oh_v2(buf: &mut Vec<u8>, msgs: &[(u8, Vec<u8>)]) -> u32 {
    let addr = buf.len() as u32;
    let mut body = Vec::new();
    for (mtype, data) in msgs {
        body.push(*mtype);
        body.extend_from_slice(&(data.len() as u16).to_le_bytes());
        body.push(0_u8);
        body.extend_from_slice(data);
    }
    let chunk_sz = (body.len() + 4) as u16;
    buf.extend_from_slice(b"OHDR");
    buf.push(2_u8);
    buf.push(0x01_u8);
    buf.extend_from_slice(&chunk_sz.to_le_bytes());
    buf.extend_from_slice(&body);
    buf.extend_from_slice(&[0_u8; 4]);
    addr
}

fn push_f64_dataset_v2(buf: &mut Vec<u8>, dims: &[usize], vals: &[f64]) -> u32 {
    let mut ds = vec![2_u8, dims.len() as u8, 0, 0];
    for &d in dims {
        ds.extend_from_slice(&(d as u32).to_le_bytes());
    }
    let mut dt = vec![0x11_u8, 0x20, 0, 0];
    dt.extend_from_slice(&8_u32.to_le_bytes());
    let payload: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut layout = vec![3_u8, 0_u8];
    layout.extend_from_slice(&(payload.len() as u16).to_le_bytes());
    layout.extend_from_slice(&payload);
    push_oh_v2(buf, &[(0x01, ds), (0x03, dt), (0x08, layout)])
}

fn push_f32_dataset_v2(buf: &mut Vec<u8>, dims: &[usize], vals: &[f32]) -> u32 {
    let mut ds = vec![2_u8, dims.len() as u8, 0, 0];
    for &d in dims {
        ds.extend_from_slice(&(d as u32).to_le_bytes());
    }
    let mut dt = vec![0x11_u8, 0x20, 0, 0];
    dt.extend_from_slice(&4_u32.to_le_bytes());
    let payload: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut layout = vec![3_u8, 0_u8];
    layout.extend_from_slice(&(payload.len() as u16).to_le_bytes());
    layout.extend_from_slice(&payload);
    push_oh_v2(buf, &[(0x01, ds), (0x03, dt), (0x08, layout)])
}

fn link_v2_msg(name: &str, target_oh: u32) -> (u8, Vec<u8>) {
    let mut msg = vec![1_u8, 0_u8, name.len() as u8];
    msg.extend_from_slice(name.as_bytes());
    msg.extend_from_slice(&target_oh.to_le_bytes());
    (0x06, msg)
}

#[test]
fn test_aesopus_h5_allows_nonfinite_scalars_and_1d_arrays() {
    let mut buf = vec![0_u8; 48];
    buf[..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    buf[8] = 2; // superblock v2
    buf[9] = 4; // off_size = 4
    buf[10] = 4; // len_size = 4

    let oh_zsun = push_f64_dataset_v2(&mut buf, &[], &[f64::NAN]);
    let oh_fco_ref = push_f64_dataset_v2(&mut buf, &[], &[f64::INFINITY]);
    let oh_fc_ref = push_f64_dataset_v2(&mut buf, &[], &[-0.5]);
    let oh_fn_ref = push_f64_dataset_v2(&mut buf, &[], &[-1.1]);
    let oh_zs = push_f64_dataset_v2(&mut buf, &[1], &[0.02]);
    let oh_log_rs =
        push_f64_dataset_v2(&mut buf, &[4], &[-8.0, f64::NAN, -6.0, -5.0]);
    let oh_log_ts = push_f64_dataset_v2(&mut buf, &[4], &[3.2, 3.3, 3.4, 3.5]);

    let oh_xs = push_f64_dataset_v2(&mut buf, &[1], &[f64::NAN]);
    let oh_fcos = push_f64_dataset_v2(&mut buf, &[1], &[0.0]);
    let oh_fcs = push_f64_dataset_v2(&mut buf, &[1], &[f64::NEG_INFINITY]);
    let oh_fns = push_f64_dataset_v2(&mut buf, &[1], &[0.0]);
    let oh_kap =
        push_f32_dataset_v2(&mut buf, &[4, 4, 1, 1, 1, 1], &[0.5_f32; 16]);
    let oh_zgroup = push_oh_v2(
        &mut buf,
        &[
            link_v2_msg("Xs", oh_xs),
            link_v2_msg("fCOs", oh_fcos),
            link_v2_msg("fCs", oh_fcs),
            link_v2_msg("fNs", oh_fns),
            link_v2_msg("kap", oh_kap),
        ],
    );

    let root_oh = push_oh_v2(
        &mut buf,
        &[
            link_v2_msg("Zsun", oh_zsun),
            link_v2_msg("fCO_ref", oh_fco_ref),
            link_v2_msg("fC_ref", oh_fc_ref),
            link_v2_msg("fN_ref", oh_fn_ref),
            link_v2_msg("Zs", oh_zs),
            link_v2_msg("logRs", oh_log_rs),
            link_v2_msg("logTs", oh_log_ts),
            link_v2_msg("0.020000", oh_zgroup),
        ],
    );
    let eof = buf.len() as u32;
    buf[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    buf[20..24].copy_from_slice(&eof.to_le_bytes());
    buf[24..28].copy_from_slice(&root_oh.to_le_bytes());

    let parsed = load_aesopus_hdf5_bytes(&buf).expect(
        "AESOPUS HDF5 accepts non-finite scalars/1D grids per kap_aesopus.f90",
    );
    assert!(parsed.zsun.is_nan());
    assert_eq!(parsed.fco_ref, f64::INFINITY);
    assert!(parsed.log_rs[1].is_nan());
    assert!(parsed.ts[0].xs[0].is_nan());
    assert_eq!(parsed.ts[0].fcs[0], f64::NEG_INFINITY);
}
