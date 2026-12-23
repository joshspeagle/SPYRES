// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration, end-to-end, and synthetic unit tests for STELLA S1d
//! (`stella/res/stella_extras.f90`; `#172`).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use spyres_stella::{
    begin, compute_lbol, format_obs_time_prefix, get1_data, init_stdata,
    interp_log_lbol, parse_strad_dat, run_stella_extras,
    save_day_post_lbol_max, smooth_density_in_place, tt4strad,
    StellaExtrasInputs, StellaExtrasModel, StellaExtrasOutputs, StradState,
    DAY_POST_LBOL_MAX_SPECS, NVARS,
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
    if root.join("stella_extras/mesa.vel_feII").is_file() {
        return Some(root);
    }
    assert!(
        !spyres_utils::require_zero_skips_enabled(),
        "the mesa_stella bundle (with stella_extras/) is missing (set \
         SPYRES_STELLA_BUNDLE, run `spyres data fetch --bundle mesa_stella`, \
         or set SPYRES_REQUIRE_ZERO_SKIPS=0 locally); #172"
    );
    eprintln!(
        "NOT RUN (SPYRES_REQUIRE_ZERO_SKIPS opted out): mesa_stella bundle missing"
    );
    None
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

fn assert_all_34_outputs_exact(out: &StellaExtrasOutputs, ref_dir: &Path) {
    let mut failures = Vec::new();
    let mut check_file = |name: &str, got: &str| {
        let expected = fs::read(ref_dir.join(name))
            .unwrap_or_else(|e| panic!("read ref {name}: {e}"));
        if got.as_bytes() != expected.as_slice() {
            failures.push(format!(
                "{name}: {}",
                first_diff_info(got.as_bytes(), &expected)
            ));
        }
    };

    check_file("mesa.lbol_lnuc.txt", &out.lbol_lnuc_txt);
    check_file("mesa.inner_boundary.txt", &out.inner_boundary_txt);
    check_file("mesa.swd.ph", &out.swd_ph);
    check_file("mesa.vel_feII", &out.vel_fe_ii);

    assert_eq!(
        out.day_profiles.len(),
        DAY_POST_LBOL_MAX_SPECS.len(),
        "expected 30 day_post_Lbol_max snapshots"
    );
    for ((fname, contents), (_, daystr)) in
        out.day_profiles.iter().zip(DAY_POST_LBOL_MAX_SPECS.iter())
    {
        let expected_name = format!("mesa.day{daystr}_post_Lbol_max.data");
        assert_eq!(fname, &expected_name);
        check_file(fname, contents);
    }

    assert!(
        failures.is_empty(),
        "{} of 34 stella_extras output mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

const PRF_REC_TOTAL: usize = 132_368;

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

#[allow(clippy::too_many_lines)]
fn load_last_prf_record(state: &mut StradState, prf_bytes: &[u8]) {
    let rec = &prf_bytes[prf_bytes.len() - PRF_REC_TOTAL..];
    let mut pos = 0usize;
    assert_eq!(read_i32_le(rec, &mut pos), 132_360);
    state.t = read_f64_le(rec, &mut pos);
    state.nstep = read_i32_le(rec, &mut pos);
    state.ktail = read_i32_le(rec, &mut pos);
    state.nzon = read_i32_le(rec, &mut pos);
    state.nqused = read_i32_le(rec, &mut pos);
    let _ = (
        read_i32_le(rec, &mut pos),
        read_i32_le(rec, &mut pos),
        read_i32_le(rec, &mut pos),
    );
    for slot in &mut state.nreg {
        *slot = read_i32_le(rec, &mut pos);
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
        *slot = read_f64_le(rec, &mut pos);
    }
    for slot in &mut state.dm {
        *slot = read_f64_le(rec, &mut pos);
    }
    for slot in &mut state.am {
        *slot = read_f64_le(rec, &mut pos);
    }
    for slot in [
        &mut state.dmin,
        &mut state.amini,
        &mut state.dmout,
        &mut state.amout,
    ] {
        *slot = read_f64_le(rec, &mut pos);
    }
    for slot in &mut state.yabun {
        *slot = read_f64_le(rec, &mut pos);
    }
    let n_y = usize::try_from(state.nzon).expect("nzon") * NVARS;
    for slot in &mut state.y[..n_y] {
        *slot = read_f64_le(rec, &mut pos);
    }
    state.jstart = read_i32_le(rec, &mut pos);
    state.meth = read_i32_le(rec, &mut pos);
    state.kflag = read_i32_le(rec, &mut pos);
    state.evalja = read_i32_le(rec, &mut pos) != 0;
    state.oldjac = read_i32_le(rec, &mut pos) != 0;
    state.badste = read_i32_le(rec, &mut pos) != 0;
    let _ = read_i32_le(rec, &mut pos);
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
fn stella_extras_reproduces_all_34_mesa_stella_outputs_byte_exact() {
    let Some(root) = stella_bundle_root() else {
        return;
    };
    let fe2_eta = fs::read_to_string(root.join("res_inputs/FeII_5169_eta.dat"))
        .expect("read res_inputs/FeII_5169_eta.dat");
    let hyd = fs::read_to_string(root.join("inputs/mesa.hyd"))
        .expect("read inputs/mesa.hyd");
    let abn = fs::read_to_string(root.join("inputs/mesa.abn"))
        .expect("read inputs/mesa.abn");
    let lbol = fs::read_to_string(root.join("xstella6_mesa/mesa.lbol"))
        .expect("read xstella6_mesa/mesa.lbol");
    let swd = fs::read_to_string(root.join("xstella6_mesa/mesa.swd"))
        .expect("read xstella6_mesa/mesa.swd");
    let tt = fs::read_to_string(root.join("xstella6_mesa/mesa.tt"))
        .expect("read xstella6_mesa/mesa.tt");
    let res = fs::read(root.join("xstella6_mesa/mesa.res"))
        .expect("read xstella6_mesa/mesa.res");

    let t0 = Instant::now();
    let out = run_stella_extras(&StellaExtrasInputs {
        filestr: "mesa",
        fe2_eta: &fe2_eta,
        hyd: &hyd,
        abn: &abn,
        lbol: &lbol,
        swd: &swd,
        tt: &tt,
        res: &res,
    })
    .expect("run_stella_extras");
    eprintln!(
        "stella_extras reproduced 34 files in {:.3}s",
        t0.elapsed().as_secs_f64()
    );
    assert_all_34_outputs_exact(&out, &root.join("stella_extras"));
}

#[test]
fn stella_extras_chains_rust_tt4strad_and_lbol_outputs_byte_exact() {
    let Some(root) = stella_bundle_root() else {
        return;
    };
    let mesa_dat = fs::read_to_string(root.join("strad_run/mesa.dat"))
        .expect("read strad_run/mesa.dat");
    let mesa_mod =
        fs::read(root.join("eve2/mesa.mod")).expect("read eve2/mesa.mod");
    let mesa_xni =
        fs::read(root.join("eve2/mesa.xni")).expect("read eve2/mesa.xni");
    let tables: Vec<Vec<u8>> = (1..=6)
        .map(|i| {
            fs::read(root.join(format!("xronfict/mesa.{i}")))
                .expect("read xronfict table")
        })
        .collect();
    let ab =
        fs::read(root.join("xronfict/mesa.ab")).expect("read xronfict/mesa.ab");
    let prf = fs::read(root.join("xstella6_mesa/mesa.prf")).expect("prf");
    let crv = fs::read(root.join("xstella6_mesa/mesa.crv")).expect("crv");
    let dep = fs::read(root.join("xstella6_mesa/mesa.dep")).expect("dep");
    let flx = fs::read(root.join("xstella6_mesa/mesa.flx")).expect("flx");

    let mut state = Box::new(StradState::default());
    init_stdata(&mut state);
    state.sumprf_file = "mesa.prf".to_string();
    let dat = parse_strad_dat(&mesa_dat).expect("parse mesa.dat");
    let mut dummy_res = Vec::new();
    state.begrun = true;
    begin(
        &mut state,
        &dat,
        &mesa_mod,
        &mesa_xni,
        &[
            &tables[0], &tables[1], &tables[2], &tables[3], &tables[4],
            &tables[5],
        ],
        &ab,
        &mut dummy_res,
    )
    .expect("begin");
    load_last_prf_record(&mut state, &prf);
    let post = tt4strad(&mut state, &dat, &mesa_xni, &crv, &dep, &flx)
        .expect("tt4strad");
    let lbol_bytes = compute_lbol(&state, &post.ph).expect("compute_lbol");
    let tt_str = std::str::from_utf8(&post.tt).expect("utf8 tt");
    let lbol_str = std::str::from_utf8(&lbol_bytes).expect("utf8 lbol");

    let fe2_eta = fs::read_to_string(root.join("res_inputs/FeII_5169_eta.dat"))
        .expect("read FeII_5169_eta.dat");
    let hyd = fs::read_to_string(root.join("inputs/mesa.hyd")).expect("hyd");
    let abn = fs::read_to_string(root.join("inputs/mesa.abn")).expect("abn");
    let swd =
        fs::read_to_string(root.join("xstella6_mesa/mesa.swd")).expect("swd");
    let res = fs::read(root.join("xstella6_mesa/mesa.res")).expect("res");

    let out = run_stella_extras(&StellaExtrasInputs {
        filestr: "mesa",
        fe2_eta: &fe2_eta,
        hyd: &hyd,
        abn: &abn,
        lbol: lbol_str,
        swd: &swd,
        tt: tt_str,
        res: &res,
    })
    .expect("run_stella_extras chained");
    assert_all_34_outputs_exact(&out, &root.join("stella_extras"));
}

fn synthetic_fe2_table() -> String {
    use std::fmt::Write as _;
    let mut s = String::new();
    for j in 0..41 {
        let rho = spyres_math::pow(10.0, -16.0 + 0.2 * f64::from(j));
        for i in 0..117 {
            let temp = 2000.0 * spyres_math::powi_f90(1.02, i);
            let eta = 1.0e-4;
            let _ = writeln!(s, "{rho:.6e} {temp:.6e} {eta:.6e}");
        }
    }
    s
}

#[test]
fn obs_time_prefix_brackets_and_interp_log_lbol_fallthrough_2186() {
    assert_eq!(format_obs_time_prefix(0.01), "  OBS.TIME=        0.01");
    assert_eq!(format_obs_time_prefix(0.5), "  OBS.TIME=        0.5");
    assert_eq!(format_obs_time_prefix(3.0), "  OBS.TIME=        3");
    assert_eq!(format_obs_time_prefix(42.0), "  OBS.TIME=       42");
    assert_eq!(format_obs_time_prefix(163.0), "  OBS.TIME=      163");

    let ts = [1.0, 2.0, 4.0];
    let ls = [40.0, 42.0, 36.0];
    assert!((interp_log_lbol(1.5, &ts, &ls) - 41.0).abs() < 1.0e-12);
    // Lower- and upper-bound fallthrough (#2186).
    assert_eq!(interp_log_lbol(0.5, &ts, &ls).to_bits(), 36.0_f64.to_bits());
    assert_eq!(interp_log_lbol(4.0, &ts, &ls).to_bits(), 36.0_f64.to_bits());
    assert_eq!(interp_log_lbol(9.0, &ts, &ls).to_bits(), 36.0_f64.to_bits());
}

#[test]
fn smooth_density_matches_five_pass_gauss_seidel_in_place() {
    let input = [1.0, 2.0, 10.0, 2.0, 1.0];
    let mut manual = input;
    for _ in 0..5 {
        for k in 1..4 {
            manual[k] = (manual[k - 1] + manual[k] + manual[k + 1]) / 3.0;
        }
    }
    let got = smooth_density_in_place(&input);
    for i in 0..input.len() {
        assert_eq!(got[i].to_bits(), manual[i].to_bits());
    }
    // Endpoints remain untouched.
    assert_eq!(got[0].to_bits(), input[0].to_bits());
    assert_eq!(got[4].to_bits(), input[4].to_bits());
}

#[test]
fn get1_data_and_save_day_post_lbol_max_cover_edge_and_zero_isotopes() {
    let model = StellaExtrasModel {
        zone: 2,
        num_models: 2,
        mass_ib: 1.0,
        star_mass: 2.0,
        t: vec![1.0, 3.0],
        m: vec![1.0, 2.0],
        dm: vec![0.4, 0.6],
        h: vec![0.7, 0.6],
        he: vec![0.28, 0.38],
        c: vec![0.001; 2],
        n: vec![0.001; 2],
        o: vec![0.001; 2],
        ne: vec![0.001; 2],
        na: vec![0.001; 2],
        mg: vec![0.001; 2],
        al: vec![0.001; 2],
        si: vec![0.001; 2],
        s: vec![0.001; 2],
        ar: vec![0.001; 2],
        ca: vec![0.001; 2],
        fe: vec![0.001; 2],
        ni: vec![0.001; 2],
        r: vec![1.0e12, 2.0e12, 1.5e12, 2.5e12],
        xm: vec![1.0, 2.0, 1.0, 2.0],
        v: vec![1.0, 3.0, 2.0, 4.0],
        temp: vec![1.0e4; 4],
        tempr: vec![1.0e4; 4],
        den: vec![1.0e-10; 4],
        kap: vec![0.3; 4],
        tau: vec![1.0, 0.0, 1.0, 0.0],
        lum: vec![1.0e40; 4],
        n_bar: vec![1.0e12; 4],
        n_e: vec![1.0e11; 4],
    };
    let d0 = get1_data(&model, 0, 0);
    let d1 = get1_data(&model, 1, 0);
    // Cell 0 averages with cell 1; outer cell 1 uses itself.
    assert_eq!(d0[3].to_bits(), (2.0e8_f64).to_bits());
    assert_eq!(d1[3].to_bits(), (3.0e8_f64).to_bits());
    // Hardcoded zero isotopes: he3(13), ti44(25), cr48(26), cr60(27), fe52(28), fe54(29), co56(31).
    for col in [13, 25, 26, 27, 28, 29, 31] {
        assert_eq!(d0[col].to_bits(), 0.0_f64.to_bits());
    }
    assert!(save_day_post_lbol_max("m", &model, 1.0, -1.0, "001")
        .unwrap()
        .is_none());
    let (fname, body) = save_day_post_lbol_max("m", &model, 1.0, 1.0, "001")
        .unwrap()
        .expect("interpolated day snapshot");
    assert_eq!(fname, "m.day001_post_Lbol_max.data");
    assert!(body.contains("days post max Lbol"));
    assert_eq!(body.lines().count(), 9);
}

#[test]
fn synthetic_quirks_2187_2188_2189_nul_res_and_parse_errors() {
    let fe2 = synthetic_fe2_table();
    let hyd = "0.0 3 0.0 0.0\n";
    let abn = "\
1 1.0 0.3 0.0 0.7 0.28 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.0 0.001
2 2.0 0.3 0.0 0.7 0.28 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.0 0.001
3 3.0 0.4 0.0 0.7 0.28 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.0 0.001
";
    // Equal first two times exercise #2188 (`num_lbol > 1` keeps entry #2);
    // negative time is skipped; entry #4 equals entry #3 and is skipped.
    let lbol = "\
    time L_ubvri L_bol XEUV IR
-0.1 0.0 30.0
1.0 0.0 40.0
1.0 0.0 41.0
2.0 0.0 39.0
2.0 0.0 42.0
";
    // Zone 2 has v == 0.0 to exercise #2189 sentinel while k == 2 triggers #2187 extrapolation.
    let swd = "\
1.0 1 0.0 12.0 1.0 4.0 0.0 -8.0 0 0 0 0 0.01
1.0 2 0.3 12.1 0.0 4.0 4.0 -8.0 0 0 0 0 0.01
1.0 3 0.5 12.2 2.0 4.0 4.0 -8.0 0 0 0 0 0.01
";
    let tt = "\
header
  time Tbb vFe Teff R1 R2 Mbol MU MB MV MI MR Mbolavg gdepos
0.8 0 0 0 0 0 0 0 0 0 0 0 0 1.0e-12
1.0 0 0 0 0 0 0 0 0 0 0 0 0 1.0e-12
";
    let mut res = Vec::new();
    res.extend_from_slice(b"====> STEP: 0 \x00\x00\x00\x00\n");
    res.extend_from_slice(b"  OBS.TIME=        1.00000 D\n");
    res.extend_from_slice(b" ZON header\n");
    for j in 1..=3 {
        res.extend_from_slice(
            format!("{j:4}-1.0 0 0 0 0 0 0 0 0 0 0 1.0E+38 0.1 {j} 1.0E+12 1.0E+11\n")
                .as_bytes(),
        );
    }

    let out = run_stella_extras(&StellaExtrasInputs {
        filestr: "syn",
        fe2_eta: &fe2,
        hyd,
        abn,
        lbol,
        swd,
        tt,
        res: &res,
    })
    .expect("synthetic run_stella_extras succeeds with NUL banner");
    // Entry #2 (logL=41.0) won because #2188 kept it; entry #4 (42.0) was skipped.
    assert!(out.lbol_lnuc_txt.contains("4.100000E+01"));
    assert!(out.inner_boundary_txt.contains("D+"));
    assert_ne!(out.vel_fe_ii.lines().nth(2).unwrap(), "");

    // Error path: mismatched idum in .abn fails loudly instead of silently jumping.
    let bad_abn = abn.replace("2 2.0", "9 2.0");
    let err = run_stella_extras(&StellaExtrasInputs {
        filestr: "syn",
        fe2_eta: &fe2,
        hyd,
        abn: &bad_abn,
        lbol,
        swd,
        tt,
        res: &res,
    })
    .expect_err("bad idum must error");
    assert!(err.to_string().contains("idum /= j"), "{err}");
}
