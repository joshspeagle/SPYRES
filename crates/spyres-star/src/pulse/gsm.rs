// SPDX-License-Identifier: GPL-3.0-or-later
//! `GSM` (GYRE Stellar Model, `star/private/pulse_gsm.f90`) exporter.

use std::fmt::Write as _;
use std::path::Path;

use super::exporters::gyre_err;
use crate::controls::StarError;
use crate::pulse::gyre_data::{get_gyre_data, GyreDataInput};
use crate::pulse::write::PulseWriteError;
use crate::state::model::StarModel;

/// Structured representation of a `GSM` (GYRE Stellar Model, `pulse_gsm.f90`)
/// dataset (`version = 110` or `120`, center-to-surface ordering).
#[derive(Debug, Clone, PartialEq)]
pub struct GsmData {
    /// Number of radial points `n`.
    pub n: usize,
    /// Total stellar mass $M_*$ ($\mathrm{g}$).
    pub m_star: f64,
    /// Photospheric radius $R_*$ ($\mathrm{cm}$).
    pub r_star: f64,
    /// Surface luminosity $L_*$ ($\mathrm{erg\,s^{-1}}$).
    pub l_star: f64,
    /// GYRE schema version (`110` or `120`).
    pub version: usize,
    /// Named 1D column datasets (`18` for v110, `19` for v120), each length `n`.
    pub datasets: Vec<(&'static str, Vec<f64>)>,
}

/// Column names for `gyre_data_schema == 110` (`star/private/pulse_gsm.f90:77-94`).
const GSM_COLS_110: [&str; 18] = [
    "r",
    "M_r",
    "L_r",
    "P",
    "T",
    "rho",
    "nabla",
    "N2",
    "Gamma_1",
    "nabla_ad",
    "delta",
    "kap",
    "kap_kap_T",
    "kap_kap_rho",
    "eps",
    "eps_eps_T",
    "eps_eps_rho",
    "Omega_rot",
];

/// Column names for `gyre_data_schema == 120` (`star/private/pulse_gsm.f90:98-116`).
const GSM_COLS_120: [&str; 19] = [
    "r",
    "M_r",
    "L_r",
    "P",
    "T",
    "rho",
    "nabla",
    "N2",
    "Gamma_1",
    "nabla_ad",
    "delta",
    "kap",
    "kap_kap_T",
    "kap_kap_rho",
    "eps",
    "eps_eps_T",
    "eps_eps_rho",
    "eps_grav",
    "Omega_rot",
];

fn pad8_len(len: usize) -> usize {
    (len + 7) & !7
}

fn push_padded8(buf: &mut Vec<u8>, data: &[u8]) {
    buf.extend_from_slice(data);
    let pad = pad8_len(data.len()) - data.len();
    buf.resize(buf.len() + pad, 0);
}

fn f64_le_datatype() -> [u8; 20] {
    let mut d = [0_u8; 20];
    d[0] = 0x11; // v1 float
    d[1] = 0x20; // little-endian, implied normalization (2 << 4)
    d[2] = 63; // sign bit position
    d[4..8].copy_from_slice(&8_u32.to_le_bytes());
    d[10..12].copy_from_slice(&64_u16.to_le_bytes());
    d[12] = 52; // exp offset
    d[13] = 11; // exp size
    d[14] = 0; // mantissa offset
    d[15] = 52; // mantissa size
    d[16..20].copy_from_slice(&1023_u32.to_le_bytes());
    d
}

fn i32_le_datatype() -> [u8; 12] {
    let mut d = [0_u8; 12];
    d[0] = 0x10; // v1 fixed-point
    d[1] = 0x08; // little-endian signed two's complement
    d[4..8].copy_from_slice(&4_u32.to_le_bytes());
    d[10..12].copy_from_slice(&32_u16.to_le_bytes());
    d
}

fn attr_msg(name: &str, dt: &[u8], val: &[u8]) -> Vec<u8> {
    let name_bytes = name.as_bytes();
    let name_sz = name_bytes.len() + 1;
    let ds = [1_u8, 0, 0, 0, 0, 0, 0, 0]; // v1 scalar dataspace
    let mut out = Vec::with_capacity(64);
    out.push(1); // version 1
    out.push(0); // reserved
    out.extend_from_slice(&(name_sz as u16).to_le_bytes());
    out.extend_from_slice(&(dt.len() as u16).to_le_bytes());
    out.extend_from_slice(&(ds.len() as u16).to_le_bytes());
    let mut name_nul = Vec::with_capacity(name_sz);
    name_nul.extend_from_slice(name_bytes);
    name_nul.push(0);
    push_padded8(&mut out, &name_nul);
    push_padded8(&mut out, dt);
    out.extend_from_slice(&ds);
    push_padded8(&mut out, val);
    out
}

fn encode_obj_header_v1(msgs: &[(u16, Vec<u8>)]) -> Vec<u8> {
    let mut body = Vec::new();
    for (kind, payload) in msgs {
        let msize = pad8_len(payload.len());
        body.extend_from_slice(&kind.to_le_bytes());
        body.extend_from_slice(&(msize as u16).to_le_bytes());
        body.push(0); // flags
        body.extend_from_slice(&[0_u8; 3]);
        push_padded8(&mut body, payload);
    }
    let mut out = Vec::with_capacity(16 + body.len());
    out.push(1); // version 1
    out.push(0); // reserved
    out.extend_from_slice(&(msgs.len() as u16).to_le_bytes());
    out.extend_from_slice(&1_u32.to_le_bytes()); // ref count
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&[0_u8; 4]);
    out.extend_from_slice(&body);
    out
}

/// Serializes `global_data` and `point_data` into HDF5 bytes matching MESA
/// `write_gsm_data` (`star/private/pulse_gsm.f90:32-128`) for
/// `gyre_data_schema == 110` or `120`.
///
/// Writes a version-0 HDF5 file containing root attributes (`n`, `M_star`,
/// `R_star`, `L_star`, `version`) and the 18 (`110`) or 19 (`120`) contiguous
/// 1D IEEE-754 binary64 datasets (`r`, `M_r`, ..., `Omega_rot`).
///
/// # Errors
/// Returns [`PulseWriteError::Upstream`] if `schema` is not `110` or `120`,
/// `global_data.len() < 3`, or any point row has fewer columns than required
/// by `schema`.
pub fn encode_gsm_hdf5(
    global_data: &[f64],
    point_data: &[Vec<f64>],
    schema: i32,
) -> Result<Vec<u8>, PulseWriteError> {
    let cols: &[&str] = match schema {
        110 => &GSM_COLS_110,
        120 => &GSM_COLS_120,
        _ => {
            return Err(PulseWriteError::Upstream(String::from(
                "write_gsm_data: invalid gyre_data_schema",
            )));
        }
    };
    if global_data.len() < 3 {
        return Err(PulseWriteError::Upstream(String::from(
            "write_gsm_data: global_data requires [M_star, R_star, L_star]",
        )));
    }
    let n = point_data.len();
    let n_cols = cols.len();
    for (j, row) in point_data.iter().enumerate() {
        if row.len() < n_cols {
            return Err(PulseWriteError::Upstream(format!(
                "write_gsm_data: point_data row {j} has {} columns, expected {n_cols}",
                row.len()
            )));
        }
    }

    let n_i32 = i32::try_from(n).map_err(|_| {
        PulseWriteError::Upstream(String::from(
            "write_gsm_data: point count overflows i32",
        ))
    })?;

    // Sort dataset (column_index, name) lexicographically by name so HDF5
    // symbol table nodes (SNOD) satisfy libhdf5 binary-search ordering.
    let mut entries: Vec<(usize, &'static str)> =
        cols.iter().copied().enumerate().collect();
    entries.sort_by(|a, b| a.1.as_bytes().cmp(b.1.as_bytes()));

    // Local heap data: offset 0 holds empty root link "\0", followed by
    // sorted link names.
    let mut heap_data = vec![0_u8];
    let mut name_offsets = Vec::with_capacity(n_cols);
    for &(_, name) in &entries {
        name_offsets.push(heap_data.len() as u64);
        heap_data.extend_from_slice(name.as_bytes());
        heap_data.push(0);
    }
    let heap_data_padded = pad8_len(heap_data.len());
    heap_data.resize(heap_data_padded, 0);

    let root_header_addr = 96_u64;
    let f64_dt = f64_le_datatype();
    let i32_dt = i32_le_datatype();
    let root_msgs_preview = vec![
        (0x0011, vec![0_u8; 16]),
        (0x000C, attr_msg("n", &i32_dt, &n_i32.to_le_bytes())),
        (
            0x000C,
            attr_msg("M_star", &f64_dt, &global_data[0].to_le_bytes()),
        ),
        (
            0x000C,
            attr_msg("R_star", &f64_dt, &global_data[1].to_le_bytes()),
        ),
        (
            0x000C,
            attr_msg("L_star", &f64_dt, &global_data[2].to_le_bytes()),
        ),
        (0x000C, attr_msg("version", &i32_dt, &schema.to_le_bytes())),
    ];
    let root_hdr_len = encode_obj_header_v1(&root_msgs_preview).len() as u64;

    let leaf_k = 16_u16; // 2*K = 32 >= 19 so one SNOD holds all columns
    let snod_len = 8 + 40 * (2 * usize::from(leaf_k));
    let btree_len = 24 + 8 + (8 + 8) * (2 * usize::from(leaf_k));
    let heap_hdr_len = 32_u64;

    let btree_addr = root_header_addr + root_hdr_len;
    let snod_addr = btree_addr + btree_len as u64;
    let heap_hdr_addr = snod_addr + snod_len as u64;
    let heap_data_addr = heap_hdr_addr + heap_hdr_len;
    let dsets_hdr_start = heap_data_addr + heap_data.len() as u64;

    // Preview one dataset object header size (all 18/19 datasets share identical
    // dataspace(16), f64 datatype(20->24), and contiguous layout v3(18->24)).
    let mut ds_msg = Vec::with_capacity(16);
    ds_msg.push(1); // version
    ds_msg.push(1); // rank
    ds_msg.push(0); // flags
    ds_msg.extend_from_slice(&[0_u8; 5]);
    ds_msg.extend_from_slice(&(n as u64).to_le_bytes());

    let dset_hdr_preview = encode_obj_header_v1(&[
        (0x0001, ds_msg.clone()),
        (0x0003, f64_dt.to_vec()),
        (0x0008, vec![0_u8; 18]),
    ]);
    let dset_hdr_len = dset_hdr_preview.len() as u64;
    let dset_data_bytes = (n * 8) as u64;
    let raw_data_start = dsets_hdr_start + (n_cols as u64) * dset_hdr_len;
    let end_of_file = raw_data_start + (n_cols as u64) * dset_data_bytes;

    let mut buf = Vec::with_capacity(end_of_file as usize);

    // 1. Version-0 Superblock (96 bytes).
    buf.extend_from_slice(&[0x89, b'H', b'D', b'F', b'\r', b'\n', 0x1a, b'\n']);
    buf.push(0); // superblock v0
    buf.push(0); // free space v0
    buf.push(0); // root symtab entry v0
    buf.push(0); // reserved
    buf.push(0); // shared header v0
    buf.push(8); // size of offsets
    buf.push(8); // size of lengths
    buf.push(0); // reserved
    buf.extend_from_slice(&leaf_k.to_le_bytes());
    buf.extend_from_slice(&leaf_k.to_le_bytes()); // internal K
    buf.extend_from_slice(&0_u32.to_le_bytes()); // consistency flags
    buf.extend_from_slice(&0_u64.to_le_bytes()); // base addr
    buf.extend_from_slice(&u64::MAX.to_le_bytes()); // free space index
    buf.extend_from_slice(&end_of_file.to_le_bytes());
    buf.extend_from_slice(&u64::MAX.to_le_bytes()); // driver info block
                                                    // Root Group Symbol Table Entry (40 bytes).
    buf.extend_from_slice(&0_u64.to_le_bytes()); // name offset ""
    buf.extend_from_slice(&root_header_addr.to_le_bytes());
    buf.extend_from_slice(&1_u32.to_le_bytes()); // cache type: group
    buf.extend_from_slice(&0_u32.to_le_bytes()); // reserved
    buf.extend_from_slice(&btree_addr.to_le_bytes());
    buf.extend_from_slice(&heap_hdr_addr.to_le_bytes());

    // 2. Root Group Object Header v1.
    let mut stab_payload = Vec::with_capacity(16);
    stab_payload.extend_from_slice(&btree_addr.to_le_bytes());
    stab_payload.extend_from_slice(&heap_hdr_addr.to_le_bytes());
    let mut root_msgs = root_msgs_preview;
    root_msgs[0].1 = stab_payload;
    buf.extend_from_slice(&encode_obj_header_v1(&root_msgs));

    // 3. Version-1 Group B-Tree (type 0, level 0, 1 entry).
    let btree_start = buf.len();
    buf.extend_from_slice(b"TREE");
    buf.push(0); // node type 0 (group)
    buf.push(0); // level 0 (leaf)
    buf.extend_from_slice(&1_u16.to_le_bytes()); // entries_used
    buf.extend_from_slice(&u64::MAX.to_le_bytes()); // left sibling
    buf.extend_from_slice(&u64::MAX.to_le_bytes()); // right sibling
    buf.extend_from_slice(&0_u64.to_le_bytes()); // key[0] = ""
    buf.extend_from_slice(&snod_addr.to_le_bytes()); // child[0]
    buf.extend_from_slice(&name_offsets[n_cols - 1].to_le_bytes()); // key[1]
    buf.resize(btree_start + btree_len, 0);

    // 4. Symbol Table Node (SNOD).
    let snod_start = buf.len();
    buf.extend_from_slice(b"SNOD");
    buf.push(1); // version 1
    buf.push(0); // reserved
    buf.extend_from_slice(&(n_cols as u16).to_le_bytes());
    for (idx, _) in entries.iter().enumerate() {
        let dset_hdr_addr = dsets_hdr_start + (idx as u64) * dset_hdr_len;
        buf.extend_from_slice(&name_offsets[idx].to_le_bytes());
        buf.extend_from_slice(&dset_hdr_addr.to_le_bytes());
        buf.extend_from_slice(&0_u32.to_le_bytes()); // cache type 0
        buf.extend_from_slice(&0_u32.to_le_bytes()); // reserved
        buf.extend_from_slice(&[0_u8; 16]); // scratch
    }
    buf.resize(snod_start + snod_len, 0);

    // 5. Local Heap header + data segment (`H5HL_FREE_NULL = 1`).
    buf.extend_from_slice(b"HEAP");
    buf.push(0); // version 0
    buf.extend_from_slice(&[0_u8; 3]);
    buf.extend_from_slice(&(heap_data.len() as u64).to_le_bytes());
    buf.extend_from_slice(&1_u64.to_le_bytes()); // head of free list (none)
    buf.extend_from_slice(&heap_data_addr.to_le_bytes());
    buf.extend_from_slice(&heap_data);

    // 6. Dataset Object Headers.
    for idx in 0..n_cols {
        let raw_addr = if n == 0 {
            u64::MAX
        } else {
            raw_data_start + (idx as u64) * dset_data_bytes
        };
        let mut layout = Vec::with_capacity(18);
        layout.push(3); // version 3
        layout.push(1); // contiguous
        layout.extend_from_slice(&raw_addr.to_le_bytes());
        layout.extend_from_slice(&dset_data_bytes.to_le_bytes());
        buf.extend_from_slice(&encode_obj_header_v1(&[
            (0x0001, ds_msg.clone()),
            (0x0003, f64_dt.to_vec()),
            (0x0008, layout),
        ]));
    }

    // 7. Contiguous 1D IEEE-754 binary64 dataset payloads (sorted order matching
    // headers).
    for &(col_idx, _) in &entries {
        for row in point_data {
            buf.extend_from_slice(&row[col_idx].to_le_bytes());
        }
    }

    Ok(buf)
}

/// Writes MESA `GSM` HDF5 pulsation output to `filename`
/// (`write_gsm_data`, `star/private/pulse_gsm.f90:32-128`).
///
/// # Errors
/// Propagates [`encode_gsm_hdf5`] validation errors or I/O errors opening or
/// writing `filename`.
pub fn write_gsm_data(
    filename: &Path,
    global_data: &[f64],
    point_data: &[Vec<f64>],
    schema: i32,
) -> Result<(), PulseWriteError> {
    let bytes = encode_gsm_hdf5(global_data, point_data, schema)?;
    std::fs::write(filename, bytes).map_err(|e| {
        PulseWriteError::Upstream(format!(
            "write_gsm_data: failed writing '{}': {e}",
            filename.display()
        ))
    })
}

/// Builds the [`GsmData`] column structure for `model` matching
/// `pulse.f90:128-129` (`get_gyre_data`) and `pulse_gsm.f90:51-118`
/// (`schema` `110` or `120`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for schemas other than `110`/`120`,
/// missing Brunt-Vaisala frequencies, short model arrays, or non-`T_tau`
/// `add_atmosphere` errors.
pub fn try_export_gsm_data(
    model: &StarModel,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
    schema: i32,
) -> Result<GsmData, StarError> {
    if schema != 110 && schema != 120 {
        return Err(StarError::InvalidInput(format!(
            "invalid gyre_data_schema {schema} for GSM (expected 110 or 120)"
        )));
    }
    let mut gyre_in = GyreDataInput::from_model(model).map_err(gyre_err)?;
    gyre_in.gyre_data_schema = schema;
    let (global_data, point_data) = get_gyre_data(
        &gyre_in,
        add_center_point,
        keep_surface_point,
        add_atmosphere,
    )
    .map_err(gyre_err)?;
    let n = point_data.len();
    let version = if schema == 110 { 110_usize } else { 120_usize };
    let cols: &[&'static str] = if schema == 110 {
        &GSM_COLS_110
    } else {
        &GSM_COLS_120
    };
    let datasets: Vec<(&'static str, Vec<f64>)> = cols
        .iter()
        .enumerate()
        .map(|(col_idx, &name)| {
            (name, point_data.iter().map(|r| r[col_idx]).collect())
        })
        .collect();

    Ok(GsmData {
        n,
        m_star: global_data[0],
        r_star: global_data[1],
        l_star: global_data[2],
        version,
        datasets,
    })
}

/// Builds the [`GsmData`] column structure for `model` (`pulse_gsm.f90`)
/// using `keep_surface_point = true`.
#[must_use]
pub fn export_gsm_data(
    model: &StarModel,
    add_center_point: bool,
    schema: usize,
) -> GsmData {
    let schema_i32 = if schema == 110 { 110 } else { 120 };
    try_export_gsm_data(model, add_center_point, true, false, schema_i32)
        .unwrap_or_else(|_| GsmData {
            n: 0,
            m_star: 0.0,
            r_star: 0.0,
            l_star: 0.0,
            version: if schema == 110 { 110 } else { 120 },
            datasets: Vec::new(),
        })
}

/// Formats [`GsmData`] as an inspection text table (`export_gsm` helper).
#[must_use]
pub(crate) fn format_gsm_text(gsm: &GsmData) -> String {
    let mut out = String::with_capacity(256 + gsm.n * 480);
    let _ = writeln!(
        out,
        "# GSM v{} n={} M_star={:.16E} R_star={:.16E} L_star={:.16E}",
        gsm.version, gsm.n, gsm.m_star, gsm.r_star, gsm.l_star
    );
    let _ = write!(out, "# {:>4}", "idx");
    for (name, _) in &gsm.datasets {
        let _ = write!(out, " {name:>26}");
    }
    out.push('\n');
    for i in 0..gsm.n {
        let _ = write!(out, "{:6}", i + 1);
        for (_, col) in &gsm.datasets {
            let _ = write!(out, " {:26.16E}", col[i]);
        }
        out.push('\n');
    }
    out
}

/// Serializes `model` in `GSM` (GYRE Stellar Model, `pulse_gsm.f90`) text form.
#[must_use]
pub fn export_gsm(model: &StarModel, add_center_point: bool) -> String {
    let gsm = export_gsm_data(model, add_center_point, 120);
    format_gsm_text(&gsm)
}
