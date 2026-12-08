// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of MESA `26.4.1` `NM_simplex` and `mod_random` oracle
//! runs (`benchmarks/fortran_mesa/simplex_oracles/`, driver linked against
//! MESA's built `libnum`).
//!
//! Each `NM_simplex` run records every callback (operation code, trial point,
//! value returned, `ierr` set) and the final counters, `ierr`, seed,
//! `f_final` and `x_final`. The replay calls `do_simplex` with a callback that
//! asserts the operation code and the trial point against the next recorded
//! row and answers with the recorded value and `ierr`, so the whole sequence
//! of trial points, every counter and the result must equal MESA's IEEE-754
//! words, and every recorded row must be consumed.

use spyres_num::{do_simplex, i4_uniform, perm_uniform, r8_uniform_01};
use spyres_num::{SimplexOp, SimplexSetup};

fn hex(h: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(h, 16).expect("hex word"))
}

fn bits(v: f64) -> String {
    format!("{:016X}", v.to_bits())
}

struct Call {
    op: i32,
    x: Vec<f64>,
    f: f64,
    ierr: i32,
}

struct Run {
    starts: Vec<(Vec<f64>, f64)>,
    calls: Vec<Call>,
    result: Vec<String>,
}

fn parse_run(text: &str, n: usize) -> Run {
    let mut run = Run {
        starts: Vec::new(),
        calls: Vec::new(),
        result: Vec::new(),
    };
    for line in text.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.first().copied() {
            Some("START") => {
                let x: Vec<f64> = t[2..2 + n].iter().map(|h| hex(h)).collect();
                run.starts.push((x, hex(t[2 + n])));
            }
            Some("CALL") => run.calls.push(Call {
                op: t[2].parse().expect("op"),
                x: t[3..3 + n].iter().map(|h| hex(h)).collect(),
                f: hex(t[3 + n]),
                ierr: t[4 + n].parse().expect("ierr"),
            }),
            Some("RESULT") => {
                run.result = t[1..].iter().map(|s| (*s).to_owned()).collect();
            }
            Some(h) if h.starts_with('#') => check_header(line),
            None => {}
            Some(other) => panic!("unexpected oracle row kind {other}"),
        }
    }
    run
}

/// Provenance lines must record the MESA release the rows came from.
fn check_header(line: &str) {
    if let Some(v) = line.strip_prefix("# MESA version:") {
        assert_eq!(v.trim(), "r26.4.1", "oracle MESA version");
    }
}

/// Inputs of one driver run (`simplex_oracle.f90`).
struct Inputs {
    n: usize,
    x_first: &'static [f64],
    x_lower: &'static [f64],
    x_upper: &'static [f64],
    x_atol: f64,
    x_rtol: f64,
    centroid_weight_power: f64,
    enforce_bounds: bool,
    adaptive_random_search: bool,
    seed: i32,
    iter_max: i32,
    fcn_calls_max: i32,
    restart: bool,
}

const DEFAULT_SEED: i32 = 1_074_698_122;

fn base(n: usize) -> Inputs {
    Inputs {
        n,
        x_first: &[],
        x_lower: &[],
        x_upper: &[],
        x_atol: 1e-10,
        x_rtol: 1e-10,
        centroid_weight_power: 0.0,
        enforce_bounds: false,
        adaptive_random_search: false,
        seed: DEFAULT_SEED,
        iter_max: 250,
        fcn_calls_max: 2000,
        restart: false,
    }
}

fn replay(name: &str, text: &str, inp: &Inputs) {
    let n = inp.n;
    let run = parse_run(text, n);
    assert!(!run.result.is_empty(), "{name}: no RESULT row");
    let setup = SimplexSetup {
        n,
        x_lower: inp.x_lower,
        x_upper: inp.x_upper,
        x_first: inp.x_first,
        start_from_given_simplex_and_f: inp.restart,
        x_atol: inp.x_atol,
        x_rtol: inp.x_rtol,
        iter_max: inp.iter_max,
        fcn_calls_max: inp.fcn_calls_max,
        centroid_weight_power: inp.centroid_weight_power,
        enforce_bounds: inp.enforce_bounds,
        adaptive_random_search: inp.adaptive_random_search,
        alpha: 1.0,
        beta: 2.0,
        gamma: 0.5,
        delta: 0.5,
    };
    let mut simplex = vec![0.0_f64; n * (n + 1)];
    let mut f = vec![0.0_f64; n + 1];
    if inp.restart {
        assert_eq!(run.starts.len(), n + 1, "{name}: START rows");
        for (j, (x, fj)) in run.starts.iter().enumerate() {
            simplex[j * n..(j + 1) * n].copy_from_slice(x);
            f[j] = *fj;
        }
    }
    let mut x_final = vec![0.0_f64; n];
    let mut seed = inp.seed;
    let mut next = 0_usize;
    let mut fcn = |_n: usize, x: &[f64], op: i32, ierr: &mut i32| -> f64 {
        let c = run
            .calls
            .get(next)
            .unwrap_or_else(|| panic!("{name}: extra call {}", next + 1));
        assert_eq!(op, c.op, "{name}: op code of call {}", next + 1);
        for i in 0..n {
            assert_eq!(
                x[i].to_bits(),
                c.x[i].to_bits(),
                "{name}: call {} x({}) {} vs {}",
                next + 1,
                i + 1,
                bits(x[i]),
                bits(c.x[i])
            );
        }
        next += 1;
        *ierr = c.ierr;
        c.f
    };
    let res = do_simplex(
        &setup,
        &mut x_final,
        &mut simplex,
        &mut f,
        &mut seed,
        &mut fcn,
    )
    .expect("do_simplex");
    assert_eq!(next, run.calls.len(), "{name}: rows consumed");
    let r = &run.result;
    assert_eq!(res.num_iters.to_string(), r[0], "{name}: num_iters");
    assert_eq!(res.num_fcn_calls.to_string(), r[1], "{name}: num_fcn_calls");
    assert_eq!(
        res.num_fcn_calls_for_ars.to_string(),
        r[2],
        "{name}: num_fcn_calls_for_ars"
    );
    assert_eq!(
        res.num_accepted_for_ars.to_string(),
        r[3],
        "{name}: num_accepted_for_ars"
    );
    assert_eq!(res.ierr.to_string(), r[4], "{name}: ierr");
    assert_eq!(seed.to_string(), r[5], "{name}: seed");
    if r[6] == "-" {
        assert!(res.f_final().is_err(), "{name}: f_final must be unset");
    } else {
        assert_eq!(
            bits(res.f_final().expect("f_final")),
            r[6],
            "{name}: f_final"
        );
        for i in 0..n {
            assert_eq!(
                bits(x_final[i]),
                r[7 + i],
                "{name}: x_final({})",
                i + 1
            );
        }
    }
}

macro_rules! run_text {
    ($path:literal) => {
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../", $path))
    };
}

const FIRST2: &[f64] = &[-0.5, 0.8];
const LO2: &[f64] = &[-2.0, -2.0];
const HI2: &[f64] = &[2.0, 2.0];

#[test]
fn simplex_rosen2_unequal_atol_rtol_matches_mesa_bit_for_bit() {
    let inp = Inputs {
        x_first: FIRST2,
        x_lower: LO2,
        x_upper: HI2,
        x_atol: 1e-6,
        x_rtol: 1e-3,
        ..base(2)
    };
    replay("rosen2_plain", run_text!(
        "benchmarks/fortran_mesa/simplex_oracles/mesa_26_4_1_simplex_rosen2_plain.hex"
    ), &inp);
}

#[test]
fn simplex_wood_with_ars_and_centroid_power_one_matches_mesa_bit_for_bit() {
    let inp = Inputs {
        x_first: &[-3.0, -1.0, -3.0, -1.0],
        x_lower: &[-4.0, -2.0, -4.0, -2.0],
        x_upper: &[2.0, 2.0, 2.0, 2.0],
        centroid_weight_power: 1.0,
        enforce_bounds: true,
        adaptive_random_search: true,
        ..base(4)
    };
    replay("wood_ars", run_text!(
        "benchmarks/fortran_mesa/simplex_oracles/mesa_26_4_1_simplex_wood_ars.hex"
    ), &inp);
}

#[test]
fn simplex_extended_rosenbrock_matches_mesa_bit_for_bit() {
    let inp = Inputs {
        x_first: &[3.0; 4],
        x_lower: &[-2.0; 4],
        x_upper: &[5.0; 4],
        centroid_weight_power: 1.0,
        enforce_bounds: true,
        adaptive_random_search: true,
        ..base(4)
    };
    replay(
        "er_ars",
        run_text!(
        "benchmarks/fortran_mesa/simplex_oracles/mesa_26_4_1_simplex_er_ars.hex"
    ),
        &inp,
    );
}

#[test]
fn simplex_centroid_power_half_with_bounds_matches_mesa_bit_for_bit() {
    let inp = Inputs {
        x_first: &[0.0; 3],
        x_lower: &[-2.0; 3],
        x_upper: &[2.0; 3],
        x_atol: 1e-8,
        x_rtol: 1e-4,
        centroid_weight_power: 0.5,
        enforce_bounds: true,
        ..base(3)
    };
    replay("quad_power_half", run_text!(
        "benchmarks/fortran_mesa/simplex_oracles/mesa_26_4_1_simplex_quad_power_half.hex"
    ), &inp);
}

#[test]
fn simplex_failed_initial_vertices_retry_halved_steps_like_mesa() {
    let inp = Inputs {
        x_first: FIRST2,
        x_lower: LO2,
        x_upper: HI2,
        ..base(2)
    };
    replay("rosen2_retry", run_text!(
        "benchmarks/fortran_mesa/simplex_oracles/mesa_26_4_1_simplex_rosen2_retry.hex"
    ), &inp);
}

#[test]
fn simplex_callback_ierr_stops_the_search_and_leaves_f_final_unset() {
    let inp = Inputs {
        x_first: FIRST2,
        x_lower: LO2,
        x_upper: HI2,
        ..base(2)
    };
    replay("rosen2_stop", run_text!(
        "benchmarks/fortran_mesa/simplex_oracles/mesa_26_4_1_simplex_rosen2_stop.hex"
    ), &inp);
}

#[test]
fn simplex_quantized_objective_shrinks_like_mesa() {
    let inp = Inputs {
        x_first: FIRST2,
        x_lower: LO2,
        x_upper: HI2,
        ..base(2)
    };
    replay("quant_shrink", run_text!(
        "benchmarks/fortran_mesa/simplex_oracles/mesa_26_4_1_simplex_quant_shrink.hex"
    ), &inp);
}

#[test]
fn simplex_callback_ierr_during_shrink_does_not_end_the_search() {
    let inp = Inputs {
        x_first: FIRST2,
        x_lower: LO2,
        x_upper: HI2,
        enforce_bounds: true,
        ..base(2)
    };
    replay("quant_shrink_fail", run_text!(
        "benchmarks/fortran_mesa/simplex_oracles/mesa_26_4_1_simplex_quant_shrink_fail.hex"
    ), &inp);
}

#[test]
fn simplex_adaptive_random_search_matches_mesa_bit_for_bit() {
    let inp = Inputs {
        x_first: &[-0.5, 0.8, 1.5],
        x_lower: &[-2.0; 3],
        x_upper: &[2.0; 3],
        enforce_bounds: true,
        adaptive_random_search: true,
        fcn_calls_max: 60,
        ..base(3)
    };
    replay("quant_ars", run_text!(
        "benchmarks/fortran_mesa/simplex_oracles/mesa_26_4_1_simplex_quant_ars.hex"
    ), &inp);
}

#[test]
fn simplex_nan_objective_values_order_and_converge_like_mesa() {
    let inp = Inputs {
        x_first: FIRST2,
        x_lower: LO2,
        x_upper: HI2,
        iter_max: 40,
        fcn_calls_max: 120,
        ..base(2)
    };
    let text = run_text!(
        "benchmarks/fortran_mesa/simplex_oracles/mesa_26_4_1_simplex_rosen2_nan_f.hex"
    );
    assert!(text.lines().any(|l| l.contains(" 7FF8000000000000 ")));
    replay("rosen2_nan_f", text, &inp);
}

#[test]
fn simplex_nan_coordinate_runs_the_convergence_maxsd_like_mesa() {
    let inp = Inputs {
        x_first: &[-0.5, f64::NAN],
        x_lower: LO2,
        x_upper: HI2,
        iter_max: 10,
        fcn_calls_max: 60,
        ..base(2)
    };
    replay("rosen2_nan_x", run_text!(
        "benchmarks/fortran_mesa/simplex_oracles/mesa_26_4_1_simplex_rosen2_nan_x.hex"
    ), &inp);
}

#[test]
fn simplex_restart_from_given_simplex_and_f_matches_mesa_bit_for_bit() {
    let inp = Inputs {
        x_first: FIRST2,
        x_lower: LO2,
        x_upper: HI2,
        restart: true,
        ..base(2)
    };
    replay("rosen2_restart", run_text!(
        "benchmarks/fortran_mesa/simplex_oracles/mesa_26_4_1_simplex_rosen2_restart.hex"
    ), &inp);
}

#[test]
fn simplex_op_codes_are_the_upstream_numbers() {
    // num_def.f90:38-44
    for (code, op) in [
        (1, SimplexOp::Initial),
        (2, SimplexOp::Reflect),
        (3, SimplexOp::Expand),
        (4, SimplexOp::Inside),
        (5, SimplexOp::Outside),
        (6, SimplexOp::Random),
        (7, SimplexOp::Shrink),
    ] {
        assert_eq!(SimplexOp::from_code(code), Some(op));
    }
    assert_eq!(SimplexOp::from_code(0), None);
    assert_eq!(SimplexOp::from_code(8), None);
}

#[test]
fn mod_random_sequences_match_mesa_bit_for_bit() {
    let text = run_text!(
        "benchmarks/fortran_mesa/simplex_oracles/mesa_26_4_1_simplex_random.hex"
    );
    let mut seed = 0_i32;
    let mut rows = 0_usize;
    let mut first_r8 = true;
    let mut i4_state: Option<(i32, i32)> = None;
    for line in text.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.first().copied() {
            Some("R8") => {
                if first_r8 {
                    seed = 12_345;
                    first_r8 = false;
                }
                let v = r8_uniform_01(&mut seed).expect("seed");
                assert_eq!(seed.to_string(), t[1], "R8 seed row {rows}");
                assert_eq!(bits(v), t[2], "R8 value row {rows}");
                rows += 1;
            }
            Some("I4") => {
                let a: i32 = t[1].parse().expect("a");
                let b: i32 = t[2].parse().expect("b");
                if i4_state != Some((a, b)) {
                    // The driver reseeds before each new (a, b) group.
                    seed = match (a, b) {
                        (1, 6) => 107_461_921,
                        (-3, 4) => 987_654_321,
                        (5, 5) => 1_074_698_122,
                        _ => panic!("unexpected I4 group {a} {b}"),
                    };
                    i4_state = Some((a, b));
                }
                let v = i4_uniform(a, b, &mut seed).expect("seed");
                assert_eq!(seed.to_string(), t[3], "I4 seed row {rows}");
                assert_eq!(v.to_string(), t[4], "I4 value row {rows}");
                rows += 1;
            }
            Some("PERM") => {
                let n: i32 = t[1].parse().expect("n");
                let base: i32 = t[2].parse().expect("base");
                seed = 24_681_357;
                // The driver draws the base-0 permutation first and the
                // base-1 one from the seed that left behind.
                if base == 1 {
                    let mut p0 = vec![0_i32; 8];
                    perm_uniform(n, 0, &mut seed, &mut p0).expect("seed");
                }
                let mut p = vec![0_i32; 8];
                perm_uniform(n, base, &mut seed, &mut p).expect("seed");
                assert_eq!(seed.to_string(), t[3], "PERM seed row {rows}");
                let want: Vec<i32> =
                    t[4..].iter().map(|s| s.parse().expect("p")).collect();
                assert_eq!(&p[..want.len()], &want[..], "PERM row {rows}");
                assert_eq!(i32::try_from(want.len()).expect("len"), n);
                rows += 1;
            }
            Some(h) if h.starts_with('#') => check_header(line),
            None => {}
            Some(other) => panic!("unexpected oracle row kind {other}"),
        }
    }
    assert_eq!(rows, 5 + 8 + 4 + 3 + 2, "every random row consumed");
}
