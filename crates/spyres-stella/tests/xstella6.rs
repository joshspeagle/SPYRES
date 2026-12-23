// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration and byte-exact tests for STELLA S1c-3 (`xstella6_mesa`; `#172`).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use spyres_stella::{
    compute_lbol, init_stdata, lthick_for_print_checked, parse_strad_dat,
    run_xstella6_mesa, run_xstella6_mesa_with_options, tt4strad, StellaError,
    StellaRunInputs, StellaRunOptions, StradState, NFREQ, NVARS,
};

fn stella_bundle_root() -> Option<PathBuf> {
    let explicit = std::env::var("SPYRES_STELLA_BUNDLE").ok();
    let explicit = explicit.as_deref().map_or("", str::trim);
    if !explicit.is_empty() {
        let root = PathBuf::from(explicit);
        assert!(
            root.is_dir(),
            "SPYRES_STELLA_BUNDLE path `{}` is not a directory",
            root.display()
        );
        return Some(root);
    }
    let root = spyres_utils::resolve_spyres_data_dir().join("mesa_stella");
    if root.join("xstella6_mesa/mesa.res").is_file() {
        return Some(root);
    }
    assert!(
        !spyres_utils::require_zero_skips_enabled(),
        "the mesa_stella bundle (with xstella6_mesa/) is missing (set \
         SPYRES_STELLA_BUNDLE, run `spyres data fetch --bundle mesa_stella`, \
         or set SPYRES_REQUIRE_ZERO_SKIPS=0 locally); #172"
    );
    eprintln!(
        "NOT RUN (SPYRES_REQUIRE_ZERO_SKIPS opted out): mesa_stella bundle missing"
    );
    None
}

struct BundleData {
    strad_1: String,
    mesa_dat: String,
    mesa_mod: Vec<u8>,
    mesa_xni: Vec<u8>,
    tables: Vec<Vec<u8>>,
    ab: Vec<u8>,
    ref_dir: PathBuf,
}

impl BundleData {
    fn load(root: &Path) -> Self {
        let strad_1 = fs::read_to_string(root.join("strad_run/strad.1"))
            .expect("read strad_run/strad.1");
        let mesa_dat = fs::read_to_string(root.join("strad_run/mesa.dat"))
            .expect("read strad_run/mesa.dat");
        let mesa_mod =
            fs::read(root.join("eve2/mesa.mod")).expect("read eve2/mesa.mod");
        let mesa_xni =
            fs::read(root.join("eve2/mesa.xni")).expect("read eve2/mesa.xni");
        let tables = (1..=6)
            .map(|i| {
                fs::read(root.join(format!("xronfict/mesa.{i}")))
                    .unwrap_or_else(|e| panic!("read xronfict/mesa.{i}: {e}"))
            })
            .collect();
        let ab = fs::read(root.join("xronfict/mesa.ab"))
            .expect("read xronfict/mesa.ab");
        Self {
            strad_1,
            mesa_dat,
            mesa_mod,
            mesa_xni,
            tables,
            ab,
            ref_dir: root.join("xstella6_mesa"),
        }
    }

    fn as_inputs(&self) -> StellaRunInputs<'_> {
        StellaRunInputs {
            strad_1: &self.strad_1,
            mesa_dat: &self.mesa_dat,
            mesa_mod: &self.mesa_mod,
            mesa_xni: &self.mesa_xni,
            opacity_tables: [
                &self.tables[0],
                &self.tables[1],
                &self.tables[2],
                &self.tables[3],
                &self.tables[4],
                &self.tables[5],
            ],
            opacity_ab: &self.ab,
        }
    }
}

fn first_diff_info(got: &[u8], expected: &[u8]) -> String {
    let limit = got.len().min(expected.len());
    for i in 0..limit {
        if got[i] != expected[i] {
            let mut line = 1usize;
            for &b in &got[..i] {
                if b == b'\n' {
                    line += 1;
                }
            }
            let gs = i.saturating_sub(24);
            let ge = (i + 32).min(got.len());
            let es = i.saturating_sub(24);
            let ee = (i + 32).min(expected.len());
            return format!(
                "len got={} expected={}, first diff at byte {i} (line {line}): \
                 got=0x{:02x} {:?} vs expected=0x{:02x} {:?}",
                got.len(),
                expected.len(),
                got[i],
                String::from_utf8_lossy(&got[gs..ge]),
                expected[i],
                String::from_utf8_lossy(&expected[es..ee]),
            );
        }
    }
    format!(
        "len mismatch: got={} expected={}",
        got.len(),
        expected.len()
    )
}

/// Apply the two strictly scoped `#1759` / `#2178` masks to `mesa.res`:
/// 1. Replace `^ RUN_TIME\(s\):.*` with ` RUN_TIME(s):<MASKED>` (`#1759`).
/// 2. In `%B:` zone-400 lines (`^400 ` followed by 75 `o`/`*` chars), replace
///    cols `41..75` (byte offsets `44..79`) with `'?'` (`#2178`, `lbalsw.f:1016-1017`).
fn mask_mesa_res(bytes: &[u8]) -> (Vec<u8>, usize, usize) {
    let mut out = Vec::with_capacity(bytes.len());
    let mut rt_masked = 0usize;
    let mut lthick_masked = 0usize;
    let mut in_b_block = false;
    let mut b_rows_seen = 0usize;

    for chunk in bytes.split_inclusive(|&b| b == b'\n') {
        let content = chunk.strip_suffix(b"\n").unwrap_or(chunk);
        let has_nl = chunk.ends_with(b"\n");
        if content.starts_with(b" RUN_TIME(s):") {
            out.extend_from_slice(b" RUN_TIME(s):<MASKED>");
            rt_masked += 1;
        } else if content == b"%B:" {
            in_b_block = true;
            b_rows_seen = 0;
            out.extend_from_slice(content);
        } else if in_b_block {
            b_rows_seen += 1;
            if b_rows_seen == 401
                && content.starts_with(b"400 ")
                && content.len() == 79
            {
                out.extend_from_slice(&content[..44]);
                out.extend_from_slice(&[b'?'; 35]);
                lthick_masked += 1;
                in_b_block = false;
            } else {
                out.extend_from_slice(content);
            }
        } else {
            out.extend_from_slice(content);
        }
        if has_nl {
            out.push(b'\n');
        }
    }
    (out, rt_masked, lthick_masked)
}

#[test]
fn lthick_for_print_checked_reports_upstream_oob_2178() {
    let mut state = StradState::default();
    // `km = 399, lfr = 41` wraps cleanly inside `COMMON /THICK/` to `(1, 400)`.
    state.lthick[StradState::lthick_idx(1, 400)] = true;
    assert_eq!(lthick_for_print_checked(&state, 41, 399), Ok(true));
    assert_eq!(lthick_for_print_checked(&state, 42, 399), Ok(false));

    // `km = 400, lfr = 41` walks past `COMMON /THICK/` (`#2178`).
    let err = lthick_for_print_checked(&state, 41, 400)
        .expect_err("expected UpstreamOutOfBounds");
    assert!(matches!(
        err,
        StellaError::UpstreamOutOfBounds {
            routine: "PRIBAL",
            index: 41,
            issue: "#2178",
            ..
        }
    ));
    let err_zero = lthick_for_print_checked(&state, 0, 1)
        .expect_err("expected UpstreamOutOfBounds for 0 index");
    assert!(matches!(
        err_zero,
        StellaError::UpstreamOutOfBounds {
            routine: "PRIBAL",
            index: 0,
            issue: "#2178",
            ..
        }
    ));
    assert_eq!(NFREQ, 40);
}

#[test]
fn xstella6_stop_file_terminates_at_step_10() {
    let Some(root) = stella_bundle_root() else {
        return;
    };
    let data = BundleData::load(&root);
    let tmp = std::env::temp_dir()
        .join(format!("spyres_stella_stop_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("create temp dir");
    fs::write(tmp.join("stop"), b"").expect("write stop file");

    let out = run_xstella6_mesa_with_options(
        &data.as_inputs(),
        &StellaRunOptions {
            max_steps: Some(30),
            run_dir: Some(&tmp),
            run_postprocess: false,
        },
    )
    .expect("run with stop file");
    let _ = fs::remove_dir_all(&tmp);

    assert_eq!(out.final_step, 10);
    assert!(out.terminated_by_stop_file);
    assert!(
        out.stdout_lines
            .iter()
            .any(|l| l == "found file named stop, so terminating run now"),
        "missing stop notice in stdout_lines: {:?}",
        out.stdout_lines
    );

    // Step 10 is the first `PRIMAG` print row (`NOUT / 10 = 10`; `mesa.res:976`).
    let ref_res =
        fs::read(data.ref_dir.join("mesa.res")).expect("read ref mesa.res");
    let (got_res, _, _) = mask_mesa_res(&out.res);
    let (exp_res, _, _) = mask_mesa_res(&ref_res);
    let got_lines: Vec<&[u8]> =
        got_res.split_inclusive(|&b| b == b'\n').collect();
    let exp_lines: Vec<&[u8]> =
        exp_res.split_inclusive(|&b| b == b'\n').collect();
    assert!(
        got_lines.len() >= 976 && exp_lines.len() >= 976,
        "step-10 mesa.res too short: got {} lines, exp {} lines",
        got_lines.len(),
        exp_lines.len()
    );
    let got_p: Vec<u8> = got_lines[..976]
        .iter()
        .copied()
        .flatten()
        .copied()
        .collect();
    let exp_p: Vec<u8> = exp_lines[..976]
        .iter()
        .copied()
        .flatten()
        .copied()
        .collect();
    assert!(
        got_p == exp_p,
        "mesa.res step-10 prefix mismatch (incl. PRIMAG line 976): {}",
        first_diff_info(&got_p, &exp_p)
    );
    let primag_row = std::str::from_utf8(got_lines[975]).expect("utf8 primag");
    assert!(
        primag_row.contains("1.00E-21"),
        "expected step-10 PRIMAG row at line 976, got {primag_row:?}"
    );
}

const PRF_REC_TOTAL: usize = 132_368;

#[test]
fn xstella6_smoke_5_steps_matches_step0_res_and_balance() {
    let Some(root) = stella_bundle_root() else {
        return;
    };
    let data = BundleData::load(&root);
    let out = run_xstella6_mesa_with_options(
        &data.as_inputs(),
        &StellaRunOptions {
            max_steps: Some(5),
            run_dir: None,
            run_postprocess: false,
        },
    )
    .expect("run 5-step smoke test");
    assert_eq!(out.final_step, 5);
    assert!(
        !out.terminated_by_stop_file,
        "unexpected stop-file termination on 5-step smoke"
    );

    let ref_res =
        fs::read(data.ref_dir.join("mesa.res")).expect("read ref mesa.res");
    let (got_res, _, _) = mask_mesa_res(&out.res);
    let (exp_res, _, _) = mask_mesa_res(&ref_res);
    let marker = b"====> STEP:   100";
    let step100 = exp_res
        .windows(marker.len())
        .position(|w| w == marker)
        .expect("step 100 banner in ref mesa.res");
    let _ = exp_res[..step100]
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |idx| idx + 1);
    let exp_res_lines: Vec<&[u8]> =
        exp_res.split_inclusive(|&b| b == b'\n').collect();
    let got_res_lines: Vec<&[u8]> =
        got_res.split_inclusive(|&b| b == b'\n').collect();
    let prefix_lines = 975usize;
    assert!(
        got_res_lines.len() >= prefix_lines
            && exp_res_lines.len() >= prefix_lines,
        "mesa.res too short: got {} lines, exp {} lines",
        got_res_lines.len(),
        exp_res_lines.len()
    );
    let got_prefix: Vec<u8> = got_res_lines[..prefix_lines]
        .iter()
        .copied()
        .flatten()
        .copied()
        .collect();
    let exp_prefix: Vec<u8> = exp_res_lines[..prefix_lines]
        .iter()
        .copied()
        .flatten()
        .copied()
        .collect();
    assert!(
        got_prefix == exp_prefix,
        "mesa.res prefix mismatch (steps 0..1): {}",
        first_diff_info(&got_prefix, &exp_prefix)
    );

    let ref_bal = fs::read(data.ref_dir.join("mesa.balance"))
        .expect("read ref mesa.balance");
    let got_bal_l1 = out
        .balance
        .split_inclusive(|&b| b == b'\n')
        .next()
        .expect("balance line 1");
    let exp_bal_l1 = ref_bal
        .split_inclusive(|&b| b == b'\n')
        .next()
        .expect("ref balance line 1");
    assert!(
        got_bal_l1 == exp_bal_l1,
        "mesa.balance line 1 mismatch: {}",
        first_diff_info(got_bal_l1, exp_bal_l1)
    );

    assert_prf_and_wc_snapshots(&out.prf, &out.crv, &out.dep, &out.flx, 5);
}

fn assert_prf_and_wc_snapshots(
    prf: &[u8],
    crv: &[u8],
    dep: &[u8],
    flx: &[u8],
    expected_step: i32,
) {
    // `stradsep5tt` saves twice when `nstep == nstmax` (loop end `:1260` and
    // final save `:1286`), each a `132,360` B payload + two 4 B markers (`#2182`).
    let (records, rem) = prf.as_chunks::<PRF_REC_TOTAL>();
    assert!(
        rem.is_empty() && records.len() == 2,
        "unexpected two-snapshot mesa.prf size: {}",
        prf.len()
    );
    for rec in records {
        let prf_head = i32::from_le_bytes(rec[0..4].try_into().expect("head"));
        let prf_tail =
            i32::from_le_bytes(rec[132_364..132_368].try_into().expect("tail"));
        assert_eq!(prf_head, 132_360);
        assert_eq!(prf_tail, 132_360);
        let prf_nstep =
            i32::from_le_bytes(rec[12..16].try_into().expect("nstep"));
        let prf_nzon =
            i32::from_le_bytes(rec[20..24].try_into().expect("nzon"));
        let prf_krad =
            i32::from_le_bytes(rec[28..32].try_into().expect("krad"));
        let prf_ncnd =
            i32::from_le_bytes(rec[32..36].try_into().expect("ncnd"));
        let prf_nfrus =
            i32::from_le_bytes(rec[36..40].try_into().expect("nfrus"));
        assert_eq!(prf_nstep, expected_step);
        assert_eq!(prf_nzon, 400);
        assert_eq!(prf_krad, 0, "stradio.f:43 omits bolM (#2182)");
        assert_eq!(prf_ncnd, 0, "stradio.f:43 omits bolM (#2182)");
        assert!(
            prf_nfrus > 0,
            "stradio.f:43 writes state.ncnd into NFRUS (#2182)"
        );
    }

    // Check `savem_wc_records` produces valid non-empty sequential records.
    for (label, bytes) in
        [("mesa.crv", crv), ("mesa.dep", dep), ("mesa.flx", flx)]
    {
        assert!(!bytes.is_empty(), "{label} should be non-empty");
        let n_rec = count_fortran_records(bytes);
        assert!(n_rec >= 1, "{label} should contain >= 1 Fortran record");
    }
}

fn read_i32_le(buf: &[u8], pos: &mut usize) -> i32 {
    let val = i32::from_le_bytes(buf[*pos..*pos + 4].try_into().expect("i32"));
    *pos += 4;
    val
}

fn read_f64_le(buf: &[u8], pos: &mut usize) -> f64 {
    let val = f64::from_le_bytes(buf[*pos..*pos + 8].try_into().expect("f64"));
    *pos += 8;
    val
}

fn count_fortran_records(bytes: &[u8]) -> usize {
    let mut pos = 0usize;
    let mut count = 0usize;
    while pos < bytes.len() {
        let head = read_i32_le(bytes, &mut pos);
        let len = usize::try_from(head).expect("non-negative record marker");
        assert!(
            pos + len + 4 <= bytes.len(),
            "truncated Fortran sequential record at byte {pos}"
        );
        pos += len;
        let tail = read_i32_le(bytes, &mut pos);
        assert_eq!(head, tail, "mismatched Fortran record markers");
        count += 1;
    }
    count
}

fn load_prf_header(state: &mut StradState, rec: &[u8], pos: &mut usize) {
    assert_eq!(read_i32_le(rec, pos), 132_360);
    state.t = read_f64_le(rec, pos);
    state.nstep = read_i32_le(rec, pos);
    state.ktail = read_i32_le(rec, pos);
    state.nzon = read_i32_le(rec, pos);
    state.nqused = read_i32_le(rec, pos);
    let _krad_stradio = read_i32_le(rec, pos);
    let _ncnd_stradio = read_i32_le(rec, pos);
    let _nfrus_stradio = read_i32_le(rec, pos);
    for slot in &mut state.nreg {
        *slot = read_i32_le(rec, pos);
    }
    for slot in [
        &mut state.xa,
        &mut state.ya,
        &mut state.eos.xyza,
        &mut state.eko,
        &mut state.radbeg,
        &mut state.rce,
        &mut state.elost,
        &mut state.ulgcap,
        &mut state.ulgeps,
        &mut state.ulgp,
        &mut state.ulgv,
        &mut state.ulge,
        &mut state.uepri,
        &mut state.utime,
        &mut state.up,
        &mut state.upi,
        &mut state.ue,
        &mut state.uei,
        &mut state.ck1,
        &mut state.ck2,
        &mut state.cfr,
        &mut state.craold,
        &mut state.um,
        &mut state.uv,
        &mut state.urm,
    ] {
        *slot = read_f64_le(rec, pos);
    }
    for slot in &mut state.dm {
        *slot = read_f64_le(rec, pos);
    }
    for slot in &mut state.am {
        *slot = read_f64_le(rec, pos);
    }
    for slot in [
        &mut state.dmin,
        &mut state.amini,
        &mut state.dmout,
        &mut state.amout,
    ] {
        *slot = read_f64_le(rec, pos);
    }
    for slot in &mut state.yabun {
        *slot = read_f64_le(rec, pos);
    }
    let n_y = usize::try_from(state.nzon).expect("nzon") * NVARS;
    for slot in &mut state.y[..n_y] {
        *slot = read_f64_le(rec, pos);
    }
}

fn load_last_prf_record(state: &mut StradState, prf_bytes: &[u8]) {
    assert!(
        prf_bytes.len() >= PRF_REC_TOTAL
            && prf_bytes.len().is_multiple_of(PRF_REC_TOTAL),
        "unexpected mesa.prf length {}",
        prf_bytes.len()
    );
    let rec = &prf_bytes[prf_bytes.len() - PRF_REC_TOTAL..];
    let mut pos = 0usize;
    load_prf_header(state, rec, &mut pos);
    state.jstart = read_i32_le(rec, &mut pos);
    state.meth = read_i32_le(rec, &mut pos);
    state.kflag = read_i32_le(rec, &mut pos);
    state.evalja = read_i32_le(rec, &mut pos) != 0;
    state.oldjac = read_i32_le(rec, &mut pos) != 0;
    state.badste = read_i32_le(rec, &mut pos) != 0;
    let _nclast = read_i32_le(rec, &mut pos);
    state.nfun = read_i32_le(rec, &mut pos);
    state.njac = read_i32_le(rec, &mut pos);
    state.niter = read_i32_le(rec, &mut pos);
    state.nfail = read_i32_le(rec, &mut pos);
    state.meo = read_i32_le(rec, &mut pos);
    state.nold = read_i32_le(rec, &mut pos);
    state.lnq = read_i32_le(rec, &mut pos);
    state.idoub = read_i32_le(rec, &mut pos);
    for slot in &mut state.nthick {
        *slot = read_i32_le(rec, &mut pos);
    }
    for slot in &mut state.lthick {
        *slot = read_i32_le(rec, &mut pos) != 0;
    }
    for slot in [
        &mut state.hused,
        &mut state.rmax,
        &mut state.trend,
        &mut state.oldl0,
        &mut state.rc,
        &mut state.hold,
        &mut state.edn,
        &mut state.e_err,
        &mut state.eup,
        &mut state.bnd,
        &mut state.epsold,
        &mut state.told,
        &mut state.tauold,
        &mut state.amht,
        &mut state.eburst,
        &mut state.tburst,
        &mut state.amni,
        &mut state.xmni,
    ] {
        *slot = read_f64_le(rec, &mut pos);
    }
    for slot in &mut state.yentot {
        *slot = read_f64_le(rec, &mut pos);
    }
    state.h = read_f64_le(rec, &mut pos);
    state.holdbl = read_f64_le(rec, &mut pos);
    state.etot0 = read_f64_le(rec, &mut pos);
    for slot in &mut state.freq {
        *slot = read_f64_le(rec, &mut pos);
    }
    for slot in &mut state.freqmn {
        *slot = read_f64_le(rec, &mut pos);
    }
    for slot in &mut state.dlognu {
        *slot = read_f64_le(rec, &mut pos);
    }
    for slot in &mut state.weight {
        *slot = read_f64_le(rec, &mut pos);
    }
    for slot in &mut state.hnt {
        *slot = read_f64_le(rec, &mut pos);
    }
    assert_eq!(read_i32_le(rec, &mut pos), 132_360);
    assert_eq!(pos, PRF_REC_TOTAL);
}

#[test]
fn xstella6_postprocess_matches_mesa_stella_outputs_byte_exact() {
    let Some(root) = stella_bundle_root() else {
        return;
    };
    let data = BundleData::load(&root);
    let prf_bytes =
        fs::read(data.ref_dir.join("mesa.prf")).expect("read ref mesa.prf");
    let crv_bytes =
        fs::read(data.ref_dir.join("mesa.crv")).expect("read ref mesa.crv");
    let dep_bytes =
        fs::read(data.ref_dir.join("mesa.dep")).expect("read ref mesa.dep");
    let flx_bytes =
        fs::read(data.ref_dir.join("mesa.flx")).expect("read ref mesa.flx");

    let mut state = Box::new(StradState::default());
    init_stdata(&mut state);
    state.sumprf_file = "mesa.prf".to_string();
    let dat = parse_strad_dat(&data.mesa_dat).expect("parse mesa.dat");
    // Run `begin` so `ccl` and `lubv_*`/`lyman` match the post-run `StradState`
    // left in memory by `stradsep5tt` before `tt4strad` executes.
    let mut dummy_res = Vec::new();
    state.begrun = true;
    spyres_stella::begin(
        &mut state,
        &dat,
        &data.mesa_mod,
        &data.mesa_xni,
        &[
            &data.tables[0],
            &data.tables[1],
            &data.tables[2],
            &data.tables[3],
            &data.tables[4],
            &data.tables[5],
        ],
        &data.ab,
        &mut dummy_res,
    )
    .expect("begin");
    load_last_prf_record(&mut state, &prf_bytes);

    let post = tt4strad(
        &mut state,
        &dat,
        &data.mesa_xni,
        &crv_bytes,
        &dep_bytes,
        &flx_bytes,
    )
    .expect("tt4strad");
    let lbol = compute_lbol(&state, &post.ph).expect("compute_lbol");

    let mut failures = Vec::new();
    for (name, got) in [
        ("mesa.tt", &post.tt),
        ("mesa.ph", &post.ph),
        ("mesa.av", &post.av),
        ("Tbb1o.res", &post.tbb1o),
        ("Tbba1o.res", &post.tbba1o),
        ("log.res", &post.log_res),
        ("mesa.lbol", &lbol),
    ] {
        let expected = fs::read(data.ref_dir.join(name))
            .unwrap_or_else(|e| panic!("read ref {name}: {e}"));
        if got.as_slice() != expected.as_slice() {
            failures.push(format!(
                "{name} mismatch: {}",
                first_diff_info(got, &expected)
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} postprocess mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
#[ignore = "full 5,896-step xstella6_mesa run; CI-job/campaign only (#2181)"]
#[allow(clippy::too_many_lines)]
fn xstella6_reproduces_all_15_mesa_stella_outputs_byte_exact() {
    let Some(root) = stella_bundle_root() else {
        return;
    };
    let data = BundleData::load(&root);
    let t0 = Instant::now();
    let out = run_xstella6_mesa(&data.as_inputs()).expect("run_xstella6_mesa");
    let elapsed = t0.elapsed();
    eprintln!(
        "xstella6_mesa finished {} steps in {:.3}s",
        out.final_step,
        elapsed.as_secs_f64()
    );
    assert_eq!(out.final_step, 5896);

    let mut failures = Vec::new();
    let mut check_exact = |name: &str, got: &[u8]| {
        let expected = fs::read(data.ref_dir.join(name))
            .unwrap_or_else(|e| panic!("read ref {name}: {e}"));
        if got != expected.as_slice() {
            failures.push(format!(
                "{name} mismatch: {}",
                first_diff_info(got, &expected)
            ));
        }
    };

    check_exact("Tbb1o.res", &out.tbb1o);
    check_exact("Tbba1o.res", &out.tbba1o);
    check_exact("log.res", &out.log_res);
    check_exact("hapint.tst", &out.hapint);
    check_exact("mesa.balance", &out.balance);
    check_exact("mesa.swd", &out.swd);
    check_exact("mesa.prf", &out.prf);
    check_exact("mesa.crv", &out.crv);
    check_exact("mesa.dep", &out.dep);
    check_exact("mesa.flx", &out.flx);
    check_exact("mesa.ph", &out.ph);
    check_exact("mesa.av", &out.av);
    check_exact("mesa.tt", &out.tt);
    check_exact("mesa.lbol", &out.lbol);

    let ref_res =
        fs::read(data.ref_dir.join("mesa.res")).expect("read ref mesa.res");
    let (got_res, got_runtime, got_lthick) = mask_mesa_res(&out.res);
    let (exp_res, exp_runtime, exp_lthick) = mask_mesa_res(&ref_res);
    assert_eq!(
        got_runtime, 1,
        "expected exactly 1 RUN_TIME(s) line (#1759)"
    );
    assert_eq!(exp_runtime, 1);
    assert_eq!(got_lthick, 214, "expected 214 %B: zone-400 tails (#2178)");
    assert_eq!(exp_lthick, 214);
    if got_res != exp_res {
        failures.push(format!(
            "mesa.res mismatch after #1759/#2178 masks: {}",
            first_diff_info(&got_res, &exp_res)
        ));
    }
    assert!(
        failures.is_empty(),
        "{} output mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );

    // Chain Rust-generated xstella6_mesa outputs into S1d `run_stella_extras`.
    let fe2_eta = fs::read_to_string(root.join("res_inputs/FeII_5169_eta.dat"))
        .expect("read res_inputs/FeII_5169_eta.dat");
    let hyd = fs::read_to_string(root.join("inputs/mesa.hyd"))
        .expect("read inputs/mesa.hyd");
    let abn = fs::read_to_string(root.join("inputs/mesa.abn"))
        .expect("read inputs/mesa.abn");
    let extras =
        spyres_stella::run_stella_extras(&spyres_stella::StellaExtrasInputs {
            filestr: "mesa",
            fe2_eta: &fe2_eta,
            hyd: &hyd,
            abn: &abn,
            lbol: std::str::from_utf8(&out.lbol).expect("utf8 mesa.lbol"),
            swd: std::str::from_utf8(&out.swd).expect("utf8 mesa.swd"),
            tt: std::str::from_utf8(&out.tt).expect("utf8 mesa.tt"),
            res: &out.res,
        })
        .expect("run_stella_extras chained from full xstella6_mesa run");
    let extras_ref = root.join("stella_extras");
    let mut extras_failures = Vec::new();
    for (name, got) in [
        ("mesa.lbol_lnuc.txt", extras.lbol_lnuc_txt.as_bytes()),
        (
            "mesa.inner_boundary.txt",
            extras.inner_boundary_txt.as_bytes(),
        ),
        ("mesa.swd.ph", extras.swd_ph.as_bytes()),
        ("mesa.vel_feII", extras.vel_fe_ii.as_bytes()),
    ] {
        let expected = fs::read(extras_ref.join(name))
            .unwrap_or_else(|e| panic!("read ref {name}: {e}"));
        if got != expected.as_slice() {
            extras_failures.push(format!(
                "{name} mismatch: {}",
                first_diff_info(got, &expected)
            ));
        }
    }
    assert_eq!(
        extras.day_profiles.len(),
        spyres_stella::DAY_POST_LBOL_MAX_SPECS.len()
    );
    for (name, got) in &extras.day_profiles {
        let expected = fs::read(extras_ref.join(name))
            .unwrap_or_else(|e| panic!("read ref {name}: {e}"));
        if got.as_bytes() != expected.as_slice() {
            extras_failures.push(format!(
                "{name} mismatch: {}",
                first_diff_info(got.as_bytes(), &expected)
            ));
        }
    }
    assert!(
        extras_failures.is_empty(),
        "{} stella_extras output mismatches:\n{}",
        extras_failures.len(),
        extras_failures.join("\n")
    );
}
