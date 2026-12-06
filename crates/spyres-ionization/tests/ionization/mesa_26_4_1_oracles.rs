// SPDX-License-Identifier: GPL-3.0-or-later
//! Exact 0-ULP IEEE-754 parity suite for `spyres-ionization` against MESA
//! `26.4.1` (`libionization.a` + `CRMATH`,
//! `benchmarks/fortran_mesa/ionization_oracles/`).

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use spyres_ionization::fe56_he4::Fe56He4Table;
use spyres_ionization::ion_table::quad_3pt;
use spyres_ionization::ion_table_load::{locate_axis, IonTableGrid};
use spyres_ionization::{
    build_ion_axis, build_table_splines, chi_effective, chi_info,
    eval_charge_of_fe56_in_he4, eval_ionization, ion_table_filename,
    parse_float_tokens, IonError, ION_XS, ION_ZS, NUM_ION_VALS,
    NUM_ION_XS_FOR_Z,
};
use spyres_math::{with_numerics_mode, NumericsMode};
use spyres_utils::require_zero_skips_enabled;

const ION_ORACLES_TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/ionization_oracles/\
     mesa_26_4_1_ionization_oracles.tsv"
);

const ARG_NOT_PROVIDED_BITS: u64 = 0xD4B0_7582_3B6C_498A;

#[derive(Debug, Clone)]
struct OracleRow<'a> {
    idx: usize,
    kind: &'a str,
    case_id: &'a str,
    slot: &'a str,
    ierr: i32,
    int_val: i64,
    str_val: &'a str,
    hex_bits: Option<u64>,
}

fn parse_hex_bits(raw: &str) -> u64 {
    let stripped = raw
        .trim()
        .strip_prefix("0x")
        .or_else(|| raw.trim().strip_prefix("0X"))
        .unwrap_or_else(|| panic!("expected 0x hex bits, got {raw:?}"));
    u64::from_str_radix(stripped, 16)
        .unwrap_or_else(|e| panic!("invalid hex {raw:?}: {e}"))
}

fn assert_bits(label: &str, actual: f64, expected_bits: u64) {
    assert_eq!(
        actual.to_bits(),
        expected_bits,
        "{label}: bit mismatch got {:#018x} ({actual:.17e}), \
         expected {expected_bits:#018x} ({:.17e})",
        actual.to_bits(),
        f64::from_bits(expected_bits),
    );
}

fn parse_oracle_rows() -> Vec<OracleRow<'static>> {
    let mut rows = Vec::new();
    let mut saw_header = false;
    for (line_no, line) in ION_ORACLES_TSV.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !saw_header && trimmed.starts_with("kind\t") {
            saw_header = true;
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(
            cols.len(),
            8,
            "line {} expected 8 columns, got {cols:?}",
            line_no + 1
        );
        let ierr: i32 = cols[3].trim().parse().unwrap_or_else(|e| {
            panic!("line {} bad ierr {:?}: {e}", line_no + 1, cols[3])
        });
        let int_val: i64 = cols[4].trim().parse().unwrap_or_else(|e| {
            panic!("line {} bad int_val {:?}: {e}", line_no + 1, cols[4])
        });
        let hex_bits = (cols[6].trim() != "-").then(|| parse_hex_bits(cols[6]));
        rows.push(OracleRow {
            idx: rows.len(),
            kind: cols[0],
            case_id: cols[1],
            slot: cols[2],
            ierr,
            int_val,
            str_val: cols[5],
            hex_bits,
        });
    }
    assert!(
        saw_header,
        "missing TSV header in mesa_26_4_1_ionization_oracles.tsv"
    );
    assert!(!rows.is_empty(), "empty ionization oracle table");
    rows
}

fn row_f64(row: &OracleRow<'_>) -> f64 {
    f64::from_bits(row.hex_bits.unwrap_or_else(|| {
        panic!(
            "expected hex bits on {} {} {}",
            row.kind, row.case_id, row.slot
        )
    }))
}

fn row_opt_f64(row: &OracleRow<'_>) -> Option<f64> {
    let bits = row.hex_bits.unwrap_or_else(|| {
        panic!(
            "expected hex bits on {} {} {}",
            row.kind, row.case_id, row.slot
        )
    });
    (bits != ARG_NOT_PROVIDED_BITS).then(|| f64::from_bits(bits))
}

fn slot_map<'a>(
    rows: &'a [OracleRow<'a>],
    kind: &str,
) -> HashMap<&'a str, HashMap<&'a str, &'a OracleRow<'a>>> {
    let mut grouped: HashMap<&'a str, HashMap<&'a str, &'a OracleRow<'a>>> =
        HashMap::new();
    for r in rows.iter().filter(|r| r.kind == kind) {
        let prev = grouped.entry(r.case_id).or_default().insert(r.slot, r);
        assert!(
            prev.is_none(),
            "duplicate slot {kind} {} {}",
            r.case_id,
            r.slot
        );
    }
    grouped
}

fn consume_group<'a>(
    consumed: &mut [bool],
    map: &HashMap<&'a str, HashMap<&'a str, &'a OracleRow<'a>>>,
    case_id: &str,
) {
    for r in map[case_id].values() {
        consumed[r.idx] = true;
    }
}

fn ch_slot(k: usize) -> String {
    format!("ch_{:02}", k + 1)
}

fn verify_vec28<'a>(
    label: &str,
    actual: &[f64; NUM_ION_VALS],
    expected: &HashMap<&'a str, &'a OracleRow<'a>>,
    consumed: &mut [bool],
) {
    for (k, &got) in actual.iter().enumerate() {
        let key = ch_slot(k);
        let row = expected
            .get(key.as_str())
            .unwrap_or_else(|| panic!("missing channel {key} for {label}"));
        assert_eq!(row.ierr, 0, "{label} {key} expected ierr=0");
        assert_bits(
            &format!("{label} {key}"),
            got,
            row.hex_bits.expect("channel bits"),
        );
        consumed[row.idx] = true;
    }
}

fn verify_grid_and_load_chk(
    rows: &[OracleRow<'_>],
    grid: &IonTableGrid,
    consumed: &mut [bool],
) {
    let grids = slot_map(rows, "GRID");
    let chk = slot_map(rows, "LOAD_CHK");
    for (&cid, g) in &grids {
        assert_eq!(cid, "suffix_empty");
        let lq_min = row_f64(g["logQ_min"]);
        let lq_max = row_f64(g["logQ_max"]);
        let dq = row_f64(g["del_logQ"]);
        let lt_min = row_f64(g["logT_min"]);
        let lt_max = row_f64(g["logT_max"]);
        let dt = row_f64(g["del_logT"]);
        assert_bits("GRID logQ_min", grid.log_q_min, lq_min.to_bits());
        assert_bits("GRID del_logQ", grid.del_log_q, dq.to_bits());
        assert_eq!(grid.num_log_qs as i64, g["logQ_min"].int_val);
        assert_bits("GRID logT_min", grid.log_t_min, lt_min.to_bits());
        assert_bits("GRID del_logT", grid.del_log_t, dt.to_bits());
        assert_eq!(grid.num_log_ts as i64, g["logT_min"].int_val);
        assert_eq!(g["ion_version"].int_val, 51);

        let log_qs = build_ion_axis(lq_min, lq_max, dq, grid.num_log_qs);
        let log_ts = build_ion_axis(lt_min, lt_max, dt, grid.num_log_ts);
        assert_bits("GRID logQ_1", log_qs[0], g["logQ_1"].hex_bits.unwrap());
        assert_bits(
            "GRID logQ_mid",
            log_qs[87],
            g["logQ_mid"].hex_bits.unwrap(),
        );
        assert_bits(
            "GRID logQ_end",
            log_qs[grid.num_log_qs - 1],
            g["logQ_end"].hex_bits.unwrap(),
        );
        assert_bits("GRID logT_1", log_ts[0], g["logT_1"].hex_bits.unwrap());
        assert_bits(
            "GRID logT_mid",
            log_ts[50],
            g["logT_mid"].hex_bits.unwrap(),
        );
        assert_bits(
            "GRID logT_end",
            log_ts[grid.num_log_ts - 1],
            g["logT_end"].hex_bits.unwrap(),
        );

        let nt = grid.num_log_ts;
        let base = (9 * nt + 9) * 4;
        for c in 0..4 {
            let slot = format!("tbl_z5_x1_c{}", c + 1);
            assert_bits(
                &slot,
                grid.coeffs[4][0][0][base + c],
                g[slot.as_str()].hex_bits.unwrap(),
            );
        }
        consume_group(consumed, &grids, cid);
    }
    for r in rows.iter().filter(|r| r.kind == "LOAD_CHK") {
        assert_eq!(r.ierr, 0);
        consumed[r.idx] = true;
        let _ = chk[r.case_id];
    }
}

fn verify_locate(
    rows: &[OracleRow<'_>],
    in_kind: &str,
    out_kind: &str,
    min_val: f64,
    del_val: f64,
    num_pts: usize,
    consumed: &mut [bool],
) {
    let inputs = slot_map(rows, in_kind);
    let outputs = slot_map(rows, out_kind);
    assert_eq!(inputs.len(), outputs.len());
    for (&cid, inp) in &inputs {
        let val = row_f64(inp["val_in"]);
        let out = &outputs[cid];
        let (idx, x0, x1, val_out) =
            locate_axis(val, min_val, del_val, num_pts);
        assert_eq!(
            idx as i64, out["x0"].int_val,
            "{out_kind} {cid} idx mismatch"
        );
        assert_bits(
            &format!("{out_kind} {cid} x0"),
            x0,
            out["x0"].hex_bits.unwrap(),
        );
        assert_bits(
            &format!("{out_kind} {cid} x1"),
            x1,
            out["x1"].hex_bits.unwrap(),
        );
        assert_bits(
            &format!("{out_kind} {cid} val_out"),
            val_out,
            out["val_out"].hex_bits.unwrap(),
        );
        consume_group(consumed, &inputs, cid);
        consume_group(consumed, &outputs, cid);
    }
}

fn verify_stage1_and_stage2_and_stage3(
    rows: &[OracleRow<'_>],
    grid: &IonTableGrid,
    consumed: &mut [bool],
) {
    // 1. Do_ion_Interpolations (DOINT)
    let do_in = slot_map(rows, "DOINT_IN");
    let do_out = slot_map(rows, "DOINT_OUT");
    for (&cid, inp) in &do_in {
        let iz = inp["logQ_in"].ierr as usize;
        let ix = inp["logQ_in"].int_val as usize;
        let iq = inp["logQ0"].ierr as usize;
        let jt = inp["logQ0"].int_val as usize;
        let res = grid.do_ion_interpolations(
            iz,
            ix,
            iq,
            jt,
            row_f64(inp["logQ0"]),
            row_f64(inp["logQ_in"]),
            row_f64(inp["logQ1"]),
            row_f64(inp["logT0"]),
            row_f64(inp["logT_in"]),
            row_f64(inp["logT1"]),
        );
        verify_vec28(&format!("DOINT {cid}"), &res, &do_out[cid], consumed);
        consume_group(consumed, &do_in, cid);
    }

    // 2. Get_ion_XTable_Results (XTBL)
    let xt_in = slot_map(rows, "XTBL_IN");
    let xt_out = slot_map(rows, "XTBL_OUT");
    for (&cid, inp) in &xt_in {
        let iz = inp["logRho"].ierr as usize;
        let ix = inp["logRho"].int_val as usize;
        let lr = row_f64(inp["logRho"]);
        let lt = row_f64(inp["logT"]);
        let qt = grid.prepare_qt_basis(lr, lt);
        let res = grid.eval_xtable(ix, iz, &qt);
        verify_vec28(&format!("XTBL {cid}"), &res, &xt_out[cid], consumed);
        consume_group(consumed, &xt_in, cid);
    }

    // 3. Get_ion_for_X (X)
    let x_in = slot_map(rows, "X_IN");
    let x_out = slot_map(rows, "X_OUT");
    let qt_probe = grid.prepare_qt_basis(-5.0, 4.5);
    assert!(matches!(
        grid.try_eval_for_x(0, f64::NAN, &qt_probe),
        Err(IonError::InvalidInput { .. })
    ));
    for (&cid, inp) in &x_in {
        let iz = inp["X"].ierr as usize;
        let x = row_f64(inp["X"]);
        let lr = row_f64(inp["logRho"]);
        let lt = row_f64(inp["logT"]);
        let qt = grid.prepare_qt_basis(lr, lt);
        let res = grid.eval_for_x(iz, x, &qt);
        let res_checked =
            grid.try_eval_for_x(iz, x, &qt).expect("finite X succeeds");
        for (k, (&a, &b)) in res.iter().zip(res_checked.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "X {cid} checked mismatch k={k}"
            );
        }
        verify_vec28(&format!("X {cid}"), &res, &x_out[cid], consumed);
        consume_group(consumed, &x_in, cid);
    }

    // 4. Get_ion_ZResults + do_interp2 + quad_3pt (Z)
    let z_in = slot_map(rows, "Z_IN");
    let z_out = slot_map(rows, "Z_OUT");
    for (&cid, inp) in &z_in {
        let z = row_f64(inp["Z"]);
        let x = row_f64(inp["X"]);
        let lr = row_f64(inp["logRho"]);
        let lt = row_f64(inp["logT"]);
        let res = grid.eval_generic(z, x, lr, lt);
        verify_vec28(&format!("Z {cid}"), &res, &z_out[cid], consumed);

        let qt = grid.prepare_qt_basis(lr, lt);
        let x_clamped = if x < 1.0e-20 { 0.0 } else { x };
        if z > ION_ZS[2] && z <= ION_ZS[4] - 1.0e-6 {
            let (iz1, iz2) = if z <= ION_ZS[3] { (2, 3) } else { (3, 4) };
            let r2z = grid.interp2_z(iz1, iz2, z, x_clamped, &qt);
            for (k, (&a, &b)) in res.iter().zip(r2z.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "interp2_z {cid} k={k}");
            }
        } else if (1.0e-6..=ION_ZS[2]).contains(&z) {
            let r0 = grid.eval_for_x(0, x_clamped, &qt);
            let r1 = grid.eval_for_x(1, x_clamped, &qt);
            let r2 = grid.eval_for_x(2, x_clamped, &qt);
            let rq = quad_3pt(ION_ZS[1] - ION_ZS[0], z, &r0, &r1, &r2);
            for (k, (&a, &b)) in res.iter().zip(rq.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "quad_3pt {cid} k={k}");
            }
        }
        consume_group(consumed, &z_in, cid);
    }
}

fn verify_eval_results_and_errors(
    rows: &[OracleRow<'_>],
    grid: &IonTableGrid,
    consumed: &mut [bool],
) {
    let res_in = slot_map(rows, "RES_IN");
    let res_out = slot_map(rows, "RES_OUT");
    let lib_out = slot_map(rows, "LIB_OUT");
    for (&cid, inp) in &res_in {
        assert!(
            cid.starts_with("empty_"),
            "unexpected non-hermetic RES_IN case {cid}"
        );
        let z = row_f64(inp["Z"]);
        let x = row_f64(inp["X"]);
        let rho = row_opt_f64(inp["Rho"]);
        let lr = row_opt_f64(inp["logRho"]);
        let t = row_opt_f64(inp["T"]);
        let lt = row_opt_f64(inp["logT"]);

        let g_res = grid.eval(z, x, rho, lr, t, lt).unwrap_or_else(|e| {
            panic!("grid.eval {cid} failed unexpectedly: {e}")
        });
        verify_vec28(&format!("RES {cid}"), &g_res, &res_out[cid], consumed);

        let l_res = eval_ionization(z, x, rho, lr, t, lt).unwrap_or_else(|e| {
            panic!("eval_ionization {cid} failed unexpectedly: {e}")
        });
        verify_vec28(&format!("LIB {cid}"), &l_res, &lib_out[cid], consumed);
        consume_group(consumed, &res_in, cid);
    }

    let err_in = slot_map(rows, "RES_ERR_IN");
    let err_out = slot_map(rows, "RES_ERR_OUT");
    for (&cid, inp) in &err_in {
        let z = row_f64(inp["Z"]);
        let x = row_f64(inp["X"]);
        let rho = row_opt_f64(inp["Rho"]);
        let lr = row_opt_f64(inp["logRho"]);
        let t = row_opt_f64(inp["T"]);
        let lt = row_opt_f64(inp["logT"]);
        let err = eval_ionization(z, x, rho, lr, t, lt)
            .expect_err(&format!("RES_ERR {cid} should return Err"));
        let expected_ierr = err_out[cid]["ierr"].ierr;
        assert_eq!(
            err.mesa_ierr(),
            expected_ierr,
            "RES_ERR {cid} mesa_ierr mismatch for {err:?}"
        );
        consume_group(consumed, &err_in, cid);
        consume_group(consumed, &err_out, cid);
    }
}

fn verify_filenames(rows: &[OracleRow<'_>], consumed: &mut [bool]) {
    let fn_in = slot_map(rows, "FNAME_IN");
    let fn_out = slot_map(rows, "FNAME_OUT");
    let base = Path::new("mesa_data/ionization_data");
    for (&cid, inp) in &fn_in {
        let v = row_f64(inp["v"]);
        let suffix = if cid.starts_with("co1_") { "_CO_1" } else { "" };
        let z1_xv = ion_table_filename(base, "ion", suffix, 1.0, v);
        let zv_xp2 = ion_table_filename(base, "ion", suffix, v, 0.2);
        let out = &fn_out[cid];
        assert_eq!(
            z1_xv.to_string_lossy(),
            out["z1_xv"].str_val,
            "FNAME {cid} z1_xv mismatch"
        );
        assert_eq!(
            zv_xp2.to_string_lossy(),
            out["zv_xp2"].str_val,
            "FNAME {cid} zv_xp2 mismatch"
        );
        consume_group(consumed, &fn_in, cid);
        consume_group(consumed, &fn_out, cid);
    }
}

fn verify_typical_charge_chi(rows: &[OracleRow<'_>], consumed: &mut [bool]) {
    let ci_in = slot_map(rows, "CHI_INFO_IN");
    let ci_out = slot_map(rows, "CHI_INFO_OUT");
    for (&cid, inp) in &ci_in {
        let (chi, c0, c1, c2) = chi_info(
            row_f64(inp["a1"]),
            row_f64(inp["z1"]),
            row_f64(inp["T"]),
            row_f64(inp["logT"]),
            row_f64(inp["rho"]),
            row_f64(inp["logrho"]),
        );
        let out = &ci_out[cid];
        assert_bits(
            &format!("CHI_INFO {cid} chi"),
            chi,
            out["chi"].hex_bits.unwrap(),
        );
        assert_bits(
            &format!("CHI_INFO {cid} c0"),
            c0,
            out["c0"].hex_bits.unwrap(),
        );
        assert_bits(
            &format!("CHI_INFO {cid} c1"),
            c1,
            out["c1"].hex_bits.unwrap(),
        );
        assert_bits(
            &format!("CHI_INFO {cid} c2"),
            c2,
            out["c2"].hex_bits.unwrap(),
        );
        consume_group(consumed, &ci_in, cid);
        consume_group(consumed, &ci_out, cid);
    }

    let ce_in = slot_map(rows, "CHIEFF_IN");
    let ce_out = slot_map(rows, "CHIEFF_OUT");
    for (&cid, inp) in &ce_in {
        let ceff = chi_effective(
            row_f64(inp["chi"]),
            row_f64(inp["c0"]),
            row_f64(inp["c1"]),
            row_f64(inp["c2"]),
            row_f64(inp["z1"]),
            row_f64(inp["z2"]),
        );
        let out = &ce_out[cid];
        assert_bits(
            &format!("CHIEFF {cid}"),
            ceff,
            out["chi_eff"].hex_bits.unwrap(),
        );
        consume_group(consumed, &ce_in, cid);
        consume_group(consumed, &ce_out, cid);
    }
}

fn write_ascii_vec(path: &Path, vals: &[f64]) {
    let mut s = String::new();
    for &v in vals {
        let _ = writeln!(s, "{v:.17e}");
    }
    fs::write(path, s).expect("write float tokens file");
}

fn verify_fe56_he4(rows: &[OracleRow<'_>], consumed: &mut [bool]) {
    let tbl = Fe56He4Table::builtin();
    let load = slot_map(rows, "FE56_LOAD");
    let ld = &load["builtin"];
    assert_eq!(tbl.log_ne.len() as i64, ld["dims"].int_val);
    assert_eq!(tbl.log_t.len() as i64, ld["ny"].int_val);
    assert_eq!(tbl.ilinx, ld["ny"].ierr == 1);
    assert_eq!(tbl.iliny, ld["iliny"].ierr == 1);
    assert_bits(
        "FE56 log_ne_1",
        tbl.log_ne[0],
        ld["log_ne_1"].hex_bits.unwrap(),
    );
    assert_bits(
        "FE56 log_ne_end",
        tbl.log_ne[tbl.log_ne.len() - 1],
        ld["log_ne_end"].hex_bits.unwrap(),
    );
    assert_bits("FE56 logT_1", tbl.log_t[0], ld["logT_1"].hex_bits.unwrap());
    assert_bits(
        "FE56 logT_end",
        tbl.log_t[tbl.log_t.len() - 1],
        ld["logT_end"].hex_bits.unwrap(),
    );
    assert_bits(
        "FE56 f1_1_1_c1",
        tbl.coeffs[0][0],
        ld["f1_1_1_c1"].hex_bits.unwrap(),
    );
    assert_bits(
        "FE56 f1_1_1_c2",
        tbl.coeffs[0][1],
        ld["f1_1_1_c2"].hex_bits.unwrap(),
    );
    let mid = 49 * tbl.log_t.len() + 14;
    for (c, &val) in tbl.coeffs[mid].iter().enumerate() {
        let slot = format!("f1_mid_c{}", c + 1);
        assert_bits(&slot, val, ld[slot.as_str()].hex_bits.unwrap());
    }
    consume_group(consumed, &load, "builtin");

    // Verify Fe56He4Table::from_files + parse_float_tokens parity against builtin.
    let tmp_fe: PathBuf = std::env::temp_dir()
        .join(format!("spyres_ion_fe56_oracle_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_fe);
    fs::create_dir_all(&tmp_fe).expect("mkdir fe56 temp");
    let p_ne = tmp_fe.join("log_ne.data");
    let p_t = tmp_fe.join("log_t.data");
    let p_z = tmp_fe.join("z.data");
    let nx = tbl.log_ne.len();
    let ny = tbl.log_t.len();
    let mut z_transposed = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        for ix in 0..nx {
            z_transposed.push(tbl.coeffs[ix * ny + iy][0]);
        }
    }
    write_ascii_vec(&p_ne, &tbl.log_ne);
    write_ascii_vec(&p_t, &tbl.log_t);
    write_ascii_vec(&p_z, &z_transposed);
    assert_eq!(parse_float_tokens(&p_ne).expect("parse log_ne").len(), nx);
    let from_f = Fe56He4Table::from_files(&p_ne, &p_t, &p_z)
        .expect("Fe56He4Table::from_files");
    for (i, (a, b)) in tbl.coeffs.iter().zip(from_f.coeffs.iter()).enumerate() {
        for c in 0..4 {
            assert_eq!(
                a[c].to_bits(),
                b[c].to_bits(),
                "from_files cell {i} c={c}"
            );
        }
    }
    let _ = fs::remove_dir_all(&tmp_fe);

    // FE56_CRE synthetic 4x4 grid with 1 NaN cell (#1242).
    let cre = slot_map(rows, "FE56_CRE");
    let cr = &cre["syn_4x4_nan"];
    let syn_lne = vec![20.0, 21.0, 22.0, 23.0];
    let syn_lt = vec![5.0, 5.5, 6.0, 6.5];
    let mut syn_z = vec![0.0_f64; 16];
    for ix in 0..4 {
        for iy in 0..4 {
            syn_z[ix * 4 + iy] =
                10.0 + ((ix + 1) as f64) + 0.5 * ((iy + 1) as f64);
        }
    }
    syn_z[4 + 1] = f64::from_bits(0x7FF8_0000_0000_0000);
    let syn_tbl =
        Fe56He4Table::from_grid(syn_lne, syn_lt, &syn_z).expect("from_grid");
    assert_eq!(syn_tbl.ilinx, cr["status"].int_val == 1);
    assert_bits(
        "FE56_CRE f_0_0_c1",
        syn_tbl.coeffs[0][0],
        cr["f_0_0_c1"].hex_bits.unwrap(),
    );
    assert_bits(
        "FE56_CRE f_1_1_c1",
        syn_tbl.coeffs[5][0],
        cr["f_1_1_c1"].hex_bits.unwrap(),
    );
    assert_bits(
        "FE56_CRE f_1_1_c2",
        syn_tbl.coeffs[5][1],
        cr["f_1_1_c2"].hex_bits.unwrap(),
    );
    consume_group(consumed, &cre, "syn_4x4_nan");

    // FE56_IN / FE56_OUT (12 valid 0-ULP + 2 explicitly rejected upstream uninit OOB reads).
    let fe_in = slot_map(rows, "FE56_IN");
    let fe_out = slot_map(rows, "FE56_OUT");
    for (&cid, inp) in &fe_in {
        let lne = row_f64(inp["log10_ne"]);
        let lt = row_f64(inp["log10_t"]);
        let out = &fe_out[cid];
        if out["z_mod"].ierr != 0 {
            assert!(
                matches!(cid, "fe_oob_low" | "fe_oob_high"),
                "unexpected failing FE56 case {cid}"
            );
            // Upstream mod_ionization.f90:195,214 leaves fval(6) uninitialized and
            // reads unset fval(1) (0x7FF4000000000000 under -finit-real=snan) on ierr=1;
            // SPYRES enforces #43 Err(IonError::Interp) instead of returning unset memory (#1285).
            assert!(matches!(tbl.eval(lne, lt), Err(IonError::Interp(_))));
            assert!(matches!(
                eval_charge_of_fe56_in_he4(lne, lt),
                Err(IonError::Interp(_))
            ));
            consume_group(consumed, &fe_in, cid);
            consume_group(consumed, &fe_out, cid);
            continue;
        }
        let v_mod = tbl.eval(lne, lt).expect("Fe56He4Table::eval");
        let v_lib = eval_charge_of_fe56_in_he4(lne, lt)
            .expect("eval_charge_of_fe56_in_he4");
        assert_bits(
            &format!("FE56 {cid} mod"),
            v_mod,
            out["z_mod"].hex_bits.unwrap(),
        );
        assert_bits(
            &format!("FE56 {cid} lib"),
            v_lib,
            out["z_lib"].hex_bits.unwrap(),
        );
        consume_group(consumed, &fe_in, cid);
        consume_group(consumed, &fe_out, cid);
    }
}

fn write_synthetic_4x4_ion_dir(dir: &Path) {
    fs::create_dir_all(dir).expect("mkdir syn ion dir");
    for (&z, &n_xs) in ION_ZS.iter().zip(NUM_ION_XS_FOR_Z.iter()) {
        for &x in ION_XS.iter().take(n_xs) {
            let p = ion_table_filename(dir, "ion", "", z, x);
            let mut s = String::from(
                "   version          X          Z   num_logTs   logT_min   \
                 logT_max   del_logT   num_logQs   logQ_min   logQ_max   \
                 del_logQ\n",
            );
            let _ = writeln!(
                s,
                "{:10}{:12.4}{:12.4}{:10}{:12.4}{:12.4}{:12.4}{:10}{:12.4}{:12.4}{:12.4}\n",
                51, x, z, 4, 3.0_f64, 3.18_f64, 0.06_f64, 4, -6.0_f64, -5.7_f64, 0.1_f64
            );
            for iq in 1..=4_usize {
                s.push_str("       logQ = logRho - 2*logT + 12\n");
                let _ =
                    writeln!(s, "{:12.4}\n", -6.0 + 0.1 * ((iq - 1) as f64));
                s.push_str(" logT vals\n");
                for jt in 1..=4_usize {
                    let _ = write!(s, "{:8.2}", 3.0 + 0.06 * ((jt - 1) as f64));
                    for v in 1..=NUM_ION_VALS {
                        if iq == 2 && jt == 2 && v == 1 {
                            s.push_str(" NaN");
                        } else {
                            let val = 0.1 * ((v + iq + jt) as f64);
                            let _ = write!(s, " {val:15.8E}");
                        }
                    }
                    s.push('\n');
                }
                if iq < 4 {
                    s.push_str("\n\n");
                }
            }
            fs::write(p, s).expect("write syn table");
        }
    }
}

fn verify_synthetic_loader(rows: &[OracleRow<'_>], consumed: &mut [bool]) {
    let syn = slot_map(rows, "LOAD_SYN");

    // 1. syn_4x4 via IonTableGrid::from_data_dir
    let tmp_syn: PathBuf = std::env::temp_dir()
        .join(format!("spyres_ion_syn4x4_oracle_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_syn);
    write_synthetic_4x4_ion_dir(&tmp_syn);
    let grid_syn = IonTableGrid::from_data_dir(&tmp_syn, "ion", "")
        .expect("from_data_dir syn");
    let _ = fs::remove_dir_all(&tmp_syn);

    let s1 = &syn["syn_4x4"];
    assert_eq!(grid_syn.num_log_qs as i64, s1["ion_read_sizes"].int_val);
    assert_eq!(grid_syn.num_log_ts as i64, s1["ion_num_logTs"].int_val);
    assert_eq!(s1["load1_status"].ierr, 0);
    // (iq=1, jt=1) -> 4 * (1 * 4 + 1) = 20
    let idx_cell = (4 + 1) * 4;
    assert_bits(
        "LOAD_SYN nan_cell_c1",
        grid_syn.coeffs[0][0][0][idx_cell],
        s1["nan_cell_c1"].hex_bits.unwrap(),
    );
    assert_bits(
        "LOAD_SYN nan_cell_c2",
        grid_syn.coeffs[0][0][0][idx_cell + 1],
        s1["nan_cell_c2"].hex_bits.unwrap(),
    );
    assert_bits(
        "LOAD_SYN clean_cell_c1",
        grid_syn.coeffs[0][0][1][idx_cell],
        s1["clean_cell_c1"].hex_bits.unwrap(),
    );
    assert_bits(
        "LOAD_SYN clean_cell_c2",
        grid_syn.coeffs[0][0][1][idx_cell + 1],
        s1["clean_cell_c2"].hex_bits.unwrap(),
    );
    consume_group(consumed, &syn, "syn_4x4");

    // 2. syn_make_interp via build_table_splines
    let log_qs: Vec<f64> = (0..4).map(|i| -6.0 + (i as f64) * 0.1).collect();
    let log_ts: Vec<f64> = (0..4).map(|j| 3.0 + (j as f64) * 0.06).collect();
    let mut raw = vec![vec![0.0_f64; 16]; NUM_ION_VALS];
    for iq in 0..4 {
        for jt in 0..4 {
            for (v, ch) in raw.iter_mut().enumerate().take(NUM_ION_VALS) {
                ch[iq * 4 + jt] =
                    0.5 * ((v + 1) as f64) + 0.1 * ((iq + 1 + jt + 1) as f64);
            }
        }
    }
    let coeffs = build_table_splines(&log_qs, &log_ts, &raw)
        .expect("build_table_splines");
    let s2 = &syn["syn_make_interp"];
    for c in 0..4 {
        let key = format!("c{}", c + 1);
        assert_bits(
            &format!("LOAD_SYN {key}"),
            coeffs[0][idx_cell + c],
            s2[key.as_str()].hex_bits.unwrap(),
        );
    }
    consume_group(consumed, &syn, "syn_make_interp");
}

#[test]
fn mesa_26_4_1_ionization_0_ulp_all_oracles() {
    let _require_zero_skips = require_zero_skips_enabled();
    with_numerics_mode(NumericsMode::Strict, || {
        let rows = parse_oracle_rows();
        let mut consumed = vec![false; rows.len()];
        let grid = IonTableGrid::from_embedded_full();

        verify_grid_and_load_chk(&rows, &grid, &mut consumed);
        verify_locate(
            &rows,
            "LOCQ_IN",
            "LOCQ_OUT",
            grid.log_q_min,
            grid.del_log_q,
            grid.num_log_qs,
            &mut consumed,
        );
        verify_locate(
            &rows,
            "LOCT_IN",
            "LOCT_OUT",
            grid.log_t_min,
            grid.del_log_t,
            grid.num_log_ts,
            &mut consumed,
        );
        verify_stage1_and_stage2_and_stage3(&rows, &grid, &mut consumed);
        verify_eval_results_and_errors(&rows, &grid, &mut consumed);
        verify_filenames(&rows, &mut consumed);
        verify_typical_charge_chi(&rows, &mut consumed);
        verify_fe56_he4(&rows, &mut consumed);
        verify_synthetic_loader(&rows, &mut consumed);

        let unconsumed: Vec<String> = rows
            .iter()
            .zip(consumed.iter())
            .filter(|&(_, &ok)| !ok)
            .map(|(r, _)| format!("{} {} {}", r.kind, r.case_id, r.slot))
            .collect();
        assert!(
            unconsumed.is_empty(),
            "unconsumed ionization oracle rows ({}):\n{}",
            unconsumed.len(),
            unconsumed.join("\n")
        );
    });
}
