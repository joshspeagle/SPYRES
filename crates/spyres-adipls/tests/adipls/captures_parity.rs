// SPDX-License-Identifier: GPL-3.0-or-later
//! 0-ULP bit-exact parity check against the MESA 26.4.1 Package A0 ADIPLS
//! captures bundle (`mesa_adipls_captures`, `SPYRES_ADIPLS_CAPTURES` or the
//! fetched copy in the data directory).
//!
//! `test_a0_captures_controls_and_modes_*` reads the bundle: for all 2,165
//! `get_modes` calls (`calls.tsv`) it derives the ADIPLS controls and checks
//! them against MESA's, and for all 27,361 modes (`modes.tsv`) it decodes
//! MESA's own `obs_st` and `csummm` through `spcout_adi`. No mode is computed
//! here; the computed-mode check is `modes_parity`. It fails when the bundle
//! is missing unless `SPYRES_REQUIRE_ZERO_SKIPS` is opted out.
//!
//! Which control columns are derived and which are round-tripped. Derived
//! independently of the row: `para_sig1` and `para_sig2` (from the inlist
//! frequency bounds, `sig_fac_*_support`, `sig_from_nu_uhz`, and the stellar
//! mass and radius `data(1:2)` of the call's stored model, a copy of the FGONG
//! `glob(1:2)` that MESA uses for `sig_fac`, confirmed by their 0-ULP match
//! on every call), and the defaults `set_adipls_controls` fills in (`nsig1`,
//! `nsig2`, `istsig`, `inomd1`, `dfsig1`, `dfsig2`, `eltrw*`, `sgtrw*`).
//! Round-tripped, read from the same row they are compared with, so they
//! test only that `set_adipls_controls` stores its arguments: `para_dfsig`,
//! `ipara_nsel`, `ipara_itrsig`, `ipara_nsig`, `ipara_iscan`, the four
//! `coutpt` integers, `para_el` and `para_els1`; `para_dels` is the
//! constant `1.0` the glue passes.

use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::Path;

use spyres_adipls::{
    parse_adipls_pruned_in, parse_redistrb_pruned_in, set_adipls_controls,
    sig_fac_adipls_support, sig_fac_astero_support, sig_from_nu_uhz,
    spcout_adi, AdiplsControlState, AdiplsInput, Csummm, ObsSt,
};
use spyres_const::STANDARD_CGRAV;

const ADIPLS_PRUNED_IN: &str = "\
2  'amdl.mesa'
9  'ttt.adipls.prt'
11 'agsm.mesa'
15 'ttt.adipls.ssm'
16 'ttt.adipls.fsm'
-1 ''
mod.osc.cst.int.out
,,,,,,,
,,1,,,,,,,,,,,,,,,,,,,,
   0,3,0,1,,,,,,,
    1,  220,   ,    1,10,,,,,,,,
,2,100,1000,,,,,,,,,,,,
,,,,,,,,,,,,,,,,
6.67430e-8
,,0,,
1,,,,,,,,,,,,,,,
5,0,0.99,,,,,,,,,,,,,,
,,,,,-1,,,,,,,,,,,,,,
9,10,,20,1,,,,,,,,
1,,,,,,,,,,,,,,,
0,,,,6,,,,,,
,,,,,-5000,100,,,,,,,,,,,,,,,,,,,,,,,,
";

const REDISTRB_2001: &str = "\
2001,,,
24,,,,,,,,,,,,,,,,,
,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,
30,,,,,,,,,
,,,,,,,,,,,
";

const REDISTRB_2201: &str = "\
2201,,,
24,,,,,,,,,,,,,,,,,
,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,
30,,,,10,,,,,
,,,,,,,,,,,
";

#[derive(Clone, Copy)]
struct CaseSpec {
    name: &'static str,
    redistrb_txt: &'static str,
    expected_nn_redist: i32,
    expected_iresa4: i32,
    expected_calls: usize,
    expected_modes: usize,
    uses_adipls_support_sig_fac: bool,
    nu_lower_factor: f64,
    nu_upper_factor: f64,
    /// Per-degree `(nu_first, nu_last)` targets (`0..=3`), `None` if `nl(l) == 0`.
    target_bounds: [Option<(f64, f64)>; 4],
}

const CASES: [CaseSpec; 5] = [
    CaseSpec {
        name: "astero_adipls",
        redistrb_txt: REDISTRB_2001,
        expected_nn_redist: 2001,
        expected_iresa4: 0,
        expected_calls: 10,
        expected_modes: 92,
        uses_adipls_support_sig_fac: true,
        nu_lower_factor: 1.0,
        nu_upper_factor: 1.0,
        target_bounds: [Some((50.0, 1000.0)), None, None, None],
    },
    CaseSpec {
        name: "surface_effects",
        redistrb_txt: REDISTRB_2001,
        expected_nn_redist: 2001,
        expected_iresa4: 0,
        expected_calls: 4,
        expected_modes: 110,
        uses_adipls_support_sig_fac: false,
        nu_lower_factor: 0.8,
        nu_upper_factor: 1.2,
        target_bounds: [
            Some((972.615, 3984.214)),
            Some((1185.604, 3913.570)),
            Some((1394.689, 3976.930)),
            Some((1591.536, 3762.530)),
        ],
    },
    CaseSpec {
        name: "example_astero",
        redistrb_txt: REDISTRB_2201,
        expected_nn_redist: 2201,
        expected_iresa4: 10,
        expected_calls: 65,
        expected_modes: 1079,
        uses_adipls_support_sig_fac: false,
        nu_lower_factor: 0.8,
        nu_upper_factor: 1.2,
        target_bounds: [
            Some((799.70, 1250.12)),
            Some((748.60, 1216.95)),
            Some((794.55, 1246.78)),
            None,
        ],
    },
    CaseSpec {
        name: "fast_scan_grid",
        redistrb_txt: REDISTRB_2201,
        expected_nn_redist: 2201,
        expected_iresa4: 10,
        expected_calls: 1107,
        expected_modes: 16301,
        uses_adipls_support_sig_fac: false,
        nu_lower_factor: 0.8,
        nu_upper_factor: 1.2,
        target_bounds: [
            Some((3223.0092, 3977.6098)),
            Some((3142.8886, 4049.0662)),
            Some((3208.5016, 3964.6278)),
            None,
        ],
    },
    CaseSpec {
        name: "fast_simplex",
        redistrb_txt: REDISTRB_2201,
        expected_nn_redist: 2201,
        expected_iresa4: 10,
        expected_calls: 979,
        expected_modes: 9779,
        uses_adipls_support_sig_fac: false,
        nu_lower_factor: 0.8,
        nu_upper_factor: 1.2,
        target_bounds: [Some((3223.1, 3373.8)), None, None, None],
    },
];

fn read_i32_le<R: Read>(r: &mut R) -> i32 {
    let mut buf = [0_u8; 4];
    r.read_exact(&mut buf).expect("read i32");
    i32::from_le_bytes(buf)
}

fn read_f64_vec_le<R: Read>(r: &mut R, count: usize) -> Vec<f64> {
    let mut bytes = vec![0_u8; count * 8];
    r.read_exact(&mut bytes).expect("read f64 vec");
    let (chunks, rem) = bytes.as_chunks::<8>();
    assert_eq!(rem, []);
    chunks.iter().map(|c| f64::from_le_bytes(*c)).collect()
}

fn parse_be_hex_bits(hex_str: &str) -> u64 {
    u64::from_str_radix(hex_str.trim(), 16)
        .unwrap_or_else(|e| panic!("invalid hex '{hex_str}': {e}"))
}

fn parse_be_hex_f64(hex_str: &str) -> f64 {
    f64::from_bits(parse_be_hex_bits(hex_str))
}

fn col_index(header: &[&str], name: &str) -> usize {
    header
        .iter()
        .position(|&h| h == name)
        .unwrap_or_else(|| panic!("missing column {name}"))
}

fn verify_call_controls(
    spec: &CaseSpec,
    adipls_in: &AdiplsInput,
    header: &[&str],
    fields: &[&str],
    call_id: usize,
    m_g: f64,
    r_cm: f64,
) {
    let col = |name: &str| col_index(header, name);
    let mut ctrl = AdiplsControlState::from_input(adipls_in);
    let degree_f64 = parse_be_hex_f64(fields[col("para_el")]);
    let el_i32 = (0_i32..=10)
        .find(|&l| f64::from(l).to_bits() == degree_f64.to_bits())
        .unwrap_or_else(|| {
            panic!("unexpected para_el {degree_f64} in {}", spec.name)
        });
    let el_usize = usize::try_from(el_i32).unwrap();
    let (nu_lo, nu_hi) = spec.target_bounds[el_usize]
        .unwrap_or_else(|| panic!("unexpected el {el_i32} in {}", spec.name));
    let nu1 = spec.nu_lower_factor * nu_lo;
    let nu2 = spec.nu_upper_factor * nu_hi;
    let sig_fac = if spec.uses_adipls_support_sig_fac {
        sig_fac_adipls_support(r_cm, STANDARD_CGRAV, m_g)
    } else {
        sig_fac_astero_support(r_cm, STANDARD_CGRAV, m_g)
    };
    let sig1 = sig_from_nu_uhz(sig_fac, nu1);
    let sig2 = sig_from_nu_uhz(sig_fac, nu2);
    let dfsig = parse_be_hex_f64(fields[col("para_dfsig")]);

    let nsel: i32 = fields[col("ipara_nsel")].parse().unwrap();
    let itrsig: i32 = fields[col("ipara_itrsig")].parse().unwrap();
    let nsig: i32 = fields[col("ipara_nsig")].parse().unwrap();
    let iscan: i32 = fields[col("ipara_iscan")].parse().unwrap();
    let irotkr: i32 = fields[col("irotkr")].parse().unwrap();
    let nprtkr: i32 = fields[col("nprtkr")].parse().unwrap();
    let igm1kr: i32 = fields[col("igm1kr")].parse().unwrap();
    let npgmkr: i32 = fields[col("npgmkr")].parse().unwrap();

    set_adipls_controls(
        &mut ctrl,
        el_i32,
        nsel,
        f64::from(el_i32),
        1.0_f64,
        itrsig,
        iscan,
        sig1,
        sig2,
        dfsig,
        nsig,
        irotkr,
        nprtkr,
        igm1kr,
        npgmkr,
    );

    let got_r = ctrl.cadr_param.to_array();
    let expected_real_cols = [
        "para_el",
        "para_els1",
        "para_dels",
        "para_dfsig1",
        "para_dfsig2",
        "para_sig1",
        "para_sig2",
        "para_dfsig",
        "para_eltrw1",
        "para_eltrw2",
        "para_sgtrw1",
        "para_sgtrw2",
    ];
    for (idx, col_name) in expected_real_cols.iter().enumerate() {
        let want_bits = parse_be_hex_bits(fields[col(col_name)]);
        assert_eq!(
            got_r[idx].to_bits(),
            want_bits,
            "{} call {call_id} {col_name}",
            spec.name
        );
    }

    let got_i = ctrl.cadi_param.to_array();
    let expected_int_cols = [
        "ipara_nsel",
        "ipara_nsig1",
        "ipara_nsig2",
        "ipara_itrsig",
        "ipara_nsig",
        "ipara_istsig",
        "ipara_inomd1",
        "ipara_iscan",
    ];
    for (idx, col_name) in expected_int_cols.iter().enumerate() {
        let want_val: i32 = fields[col(col_name)].parse().unwrap();
        assert_eq!(
            got_i[idx], want_val,
            "{} call {call_id} {col_name}",
            spec.name
        );
    }

    assert_eq!(
        ctrl.coutpt.to_array(),
        [irotkr, nprtkr, igm1kr, npgmkr],
        "{} call {call_id} coutpt",
        spec.name
    );
}

fn verify_case_modes(tap_dir: &Path, spec: &CaseSpec) -> usize {
    let modes_txt =
        fs::read_to_string(tap_dir.join("modes.tsv")).expect("read modes.tsv");
    let mut mlines = modes_txt.lines().filter(|l| !l.trim().is_empty());
    let _mheader = mlines.next().expect("modes.tsv header");
    let mut case_modes = 0_usize;
    for line in mlines {
        case_modes += 1;
        let parts: Vec<&str> = line.split('\t').collect();
        assert_eq!(parts.len(), 10);
        let expected_degree: i32 = parts[3].parse().unwrap();
        let expected_order: i32 = parts[4].parse().unwrap();
        let expected_az_order: i32 = parts[5].parse().unwrap();
        let want_freq_bits = parse_be_hex_bits(parts[6]);
        let want_inertia_bits = parse_be_hex_bits(parts[7]);

        let obs_vals: [f64; 10] = parts[8]
            .split_whitespace()
            .map(parse_be_hex_f64)
            .collect::<Vec<_>>()
            .try_into()
            .expect("10 obs_st values");
        let csum_words: [u64; 50] = parts[9]
            .split_whitespace()
            .map(parse_be_hex_bits)
            .collect::<Vec<_>>()
            .try_into()
            .expect("50 csummm values");

        let rec = spcout_adi(
            &ObsSt::from_array(obs_vals),
            &Csummm::from_bits(csum_words),
        )
        .expect("spcout_adi");
        assert_eq!(rec.el, expected_degree);
        assert_eq!(rec.order, expected_order);
        assert_eq!(rec.em, expected_az_order);
        assert_eq!(rec.cyclic_freq_uhz.to_bits(), want_freq_bits);
        assert_eq!(rec.inertia.to_bits(), want_inertia_bits);
    }
    assert_eq!(case_modes, spec.expected_modes);
    case_modes
}

/// `data(1:2)` (stellar mass and radius) of a stored call model
/// (`call_*.amdl.bin`: `int32 nn, iaa`, then `data(8)`).
fn read_amdl_mass_radius(path: &Path) -> (f64, f64) {
    let mut f = BufReader::new(File::open(path).expect("open call amdl.bin"));
    let _ = read_i32_le(&mut f);
    let _ = read_i32_le(&mut f);
    let d = read_f64_vec_le(&mut f, 2);
    (d[0], d[1])
}

fn verify_case_a0_captures(
    root: &Path,
    adipls_in: &AdiplsInput,
    spec: &CaseSpec,
) -> (usize, usize, usize) {
    let redist = parse_redistrb_pruned_in(spec.redistrb_txt)
        .expect("parse redistrb.c.pruned.in");
    assert_eq!(redist.nn, spec.expected_nn_redist);
    assert_eq!(redist.iresa4, spec.expected_iresa4);

    let tap_dir = root.join(spec.name).join("a0tap");
    assert!(
        tap_dir.is_dir(),
        "missing tap dir for {}: {}",
        spec.name,
        tap_dir.display()
    );

    let calls_txt =
        fs::read_to_string(tap_dir.join("calls.tsv")).expect("read calls.tsv");
    let mut lines = calls_txt.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<&str> = lines
        .next()
        .expect("calls.tsv header")
        .split('\t')
        .collect();

    let mut case_stored = 0_usize;
    let mut case_calls = 0_usize;

    for line in lines {
        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(fields.len(), header.len());
        case_calls += 1;

        let call_id: usize =
            fields[col_index(&header, "call_id")].parse().unwrap();
        let stored_before =
            fields[col_index(&header, "stored_before_call")] == "T";

        if stored_before {
            case_stored += 1;
        }
        let amdl = fields[col_index(&header, "amdl_file")];
        let (m_g, r_cm) = read_amdl_mass_radius(&tap_dir.join(amdl));

        verify_call_controls(
            spec, adipls_in, &header, &fields, call_id, m_g, r_cm,
        );
    }
    assert_eq!(case_calls, spec.expected_calls);
    let case_modes = verify_case_modes(&tap_dir, spec);
    (case_stored, case_calls, case_modes)
}

/// The variable that points at a capture run instead of the fetched bundle.
const BUNDLE_ENV: &str = "SPYRES_ADIPLS_CAPTURES";

fn run_all_cases(root: &Path) {
    assert!(
        root.is_dir(),
        "{BUNDLE_ENV} or the fetched bundle `{}` is not a directory",
        root.display()
    );
    let adipls_in = parse_adipls_pruned_in(ADIPLS_PRUNED_IN)
        .expect("parse adipls.c.pruned.in");
    let mut total_stored = 0_usize;
    let mut total_calls = 0_usize;
    let mut total_modes = 0_usize;
    for spec in &CASES {
        let (stored, calls, modes) =
            verify_case_a0_captures(root, &adipls_in, spec);
        total_stored += stored;
        total_calls += calls;
        total_modes += modes;
    }
    assert_eq!(total_stored, 1963);
    assert_eq!(total_calls, 2165);
    assert_eq!(total_modes, 27361);
}

#[test]
fn test_a0_captures_controls_and_modes_match_mesa() {
    let Some(root) = crate::modes_parity::captures_root_or_not_run() else {
        return;
    };
    run_all_cases(&root);
}
