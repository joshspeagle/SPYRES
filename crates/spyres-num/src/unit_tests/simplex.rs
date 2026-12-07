// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests for `simplex.rs`.

use crate::mod_random::r8_uniform_01;
use crate::mod_simplex::{do_simplex, SimplexOp, SimplexSetup};
use crate::num_lib_port::{i4_uniform, perm_uniform};
use crate::NumError;

/// Runs `do_simplex` for `n = 1` on `[x_lower, x_upper]` from `x_first`,
/// returning the callback trace `(x, op code)`.
fn run_1d(
    x_lower: f64,
    x_upper: f64,
    x_first: f64,
    iter_max: i32,
    ars: bool,
    seed: i32,
    mut value: impl FnMut(f64) -> f64,
) -> (Result<(), NumError>, Vec<(f64, SimplexOp)>) {
    let setup = SimplexSetup {
        n: 1,
        x_lower: &[x_lower],
        x_upper: &[x_upper],
        x_first: &[x_first],
        start_from_given_simplex_and_f: false,
        x_atol: 1.0e-12,
        x_rtol: 1.0e-12,
        iter_max,
        fcn_calls_max: 10,
        centroid_weight_power: 0.0,
        enforce_bounds: false,
        adaptive_random_search: ars,
        alpha: 1.0,
        beta: 2.0,
        gamma: 0.5,
        delta: 0.5,
    };
    let mut trace = Vec::new();
    let mut x_final = [0.0_f64];
    let mut simplex = [0.0_f64; 2];
    let mut f = [0.0_f64; 2];
    let mut seed = seed;
    let mut fcn = |_n: usize, x: &[f64], op: i32, ierr: &mut i32| -> f64 {
        *ierr = 0;
        trace.push((x[0], SimplexOp::from_code(op).expect("op code")));
        value(x[0])
    };
    let res = do_simplex(
        &setup,
        &mut x_final,
        &mut simplex,
        &mut f,
        &mut seed,
        &mut fcn,
    );
    (res.map(|_| ()), trace)
}

/// A zero seed is upstream's `R8_UNIFORM_01 - Fatal error!` and
/// `I4_UNIFORM - Fatal error!` stop (`num/private/mod_random.f90:175-180,
/// 354-359`): an error, with the seed left at 0 (#660).
#[test]
fn zero_seed_is_an_error_in_every_uniform_generator() {
    let mut seed = 0_i32;
    assert!(r8_uniform_01(&mut seed).is_err());
    assert_eq!(seed, 0);
    assert!(i4_uniform(1, 10, &mut seed).is_err());
    assert!(perm_uniform(4, 1, &mut seed, &mut [0_i32; 4]).is_err());
    assert_eq!(seed, 0);
}

/// `do_simplex` with `adaptive_random_search` reaches `r8_uniform_01`
/// once a contraction fails; with `seed = 0` that is an error, not a
/// substituted seed (#660).
#[test]
fn adaptive_random_search_with_zero_seed_errors() {
    // A flat objective makes every contraction fail.
    let (res, _) = run_1d(0.0, 1.0, 0.5, 5, true, 0, |_| 1.0);
    assert!(
        matches!(res, Err(NumError::InvalidParameter(m)) if m.contains("SEED = 0")),
        "{res:?}"
    );
}

#[test]
fn do_simplex_emits_upstream_operation_codes() {
    // Check `SimplexOp::info_str` / `from_info_str` parity against
    // `num/public/num_def.f90:38-44` and `num/public/num_simplex.dek:75-146`.
    let pairs = [
        (SimplexOp::Initial, "initial"),
        (SimplexOp::Reflect, "reflect"),
        (SimplexOp::Expand, "expand"),
        (SimplexOp::Inside, "inside"),
        (SimplexOp::Outside, "outside"),
        (SimplexOp::Random, "random"),
        (SimplexOp::Shrink, "shrink"),
    ];
    for (op, label) in pairs {
        assert_eq!(op.info_str(), label);
        assert_eq!(SimplexOp::from_info_str(label), Some(op));
    }

    // Exact 1D closed-form single-iteration Nelder-Mead step oracles matching
    // `num/private/mod_simplex.f90:221,239,290,302,313,319,324,366,378`.
    // Initial simplex: x_first = [1.0], span = 4.0 -> v[1] = 1.0, v[0] = 2.0.
    let run_1d = |fvals: Vec<(f64, f64)>, ars: bool| -> Vec<(f64, SimplexOp)> {
        let (res, trace) = run_1d(0.0, 4.0, 1.0, 1, ars, 107_461_921, |x| {
            fvals
                .iter()
                .find(|(pt, _)| (pt - x).abs() < 1.0e-12)
                .map_or(100.0, |&(_, v)| v)
        });
        res.expect("1D oracle completes");
        trace
    };

    // Branch 1: Reflect -> Expand (c=1, x_ref=0 with f_ref < f[l]=1 -> x_exp=-1).
    let trace_exp = run_1d(vec![(1.0, 1.0), (2.0, 4.0), (0.0, 0.5)], false);
    assert_eq!(
        trace_exp,
        vec![
            (1.0, SimplexOp::Initial),
            (2.0, SimplexOp::Initial),
            (0.0, SimplexOp::Reflect),
            (-1.0, SimplexOp::Expand),
        ]
    );

    // Branch 2: Outside contraction -> Shrink (f[s]=1 <= f_ref=2.5 < f[h]=4 -> x_con=0.5, f_con=5.0 -> x_shrink=1.5).
    let trace_out_shrink =
        run_1d(vec![(1.0, 1.0), (2.0, 4.0), (0.0, 2.5), (0.5, 5.0)], false);
    assert_eq!(
        trace_out_shrink,
        vec![
            (1.0, SimplexOp::Initial),
            (2.0, SimplexOp::Initial),
            (0.0, SimplexOp::Reflect),
            (0.5, SimplexOp::Outside),
            (1.5, SimplexOp::Shrink),
        ]
    );

    // Branch 3: Inside contraction (f_ref=6 >= f[h]=4 -> x_con=1.5).
    let trace_in =
        run_1d(vec![(1.0, 1.0), (2.0, 4.0), (0.0, 6.0), (1.5, 2.0)], false);
    assert_eq!(
        trace_in,
        vec![
            (1.0, SimplexOp::Initial),
            (2.0, SimplexOp::Initial),
            (0.0, SimplexOp::Reflect),
            (1.5, SimplexOp::Inside),
        ]
    );

    // Branch 4: Failed inside contraction with adaptive_random_search -> Random.
    let trace_ars =
        run_1d(vec![(1.0, 1.0), (2.0, 4.0), (0.0, 6.0), (1.5, 9.0)], true);
    assert_eq!(trace_ars[..4], trace_in[..4]);
    assert!(trace_ars[4..]
        .iter()
        .any(|&(_, op)| op == SimplexOp::Random));
}

/// Verifies [`SimplexOp::from_info_str`] reproduces MESA `26.4.1`
/// `simplex_op_code` (`num/public/num_simplex.dek:75-110`) and `StrLowCase`
/// (`utils/public/utils_lib.f90:839-848`) truncation and space semantics.
#[test]
fn simplex_op_from_info_str_matches_fortran_64_char_and_space_rules() {
    assert_eq!(
        SimplexOp::from_info_str("REFLECT"),
        Some(SimplexOp::Reflect)
    );
    assert_eq!(
        SimplexOp::from_info_str("InItIaL  "),
        Some(SimplexOp::Initial)
    );
    assert_eq!(SimplexOp::from_info_str(" initial"), None);
    assert_eq!(SimplexOp::from_info_str("initial\t"), None);
    assert_eq!(SimplexOp::from_info_str("initial\n"), None);
    assert_eq!(SimplexOp::from_info_str("initial\r"), None);
    assert_eq!(SimplexOp::from_info_str("\tinitial"), None);
    assert_eq!(SimplexOp::from_info_str("initial\0"), None);
    assert_eq!(SimplexOp::from_info_str("initial\u{00a0}"), None);
    assert_eq!(SimplexOp::from_info_str("shrin\u{212a}"), None);
    assert_eq!(SimplexOp::from_info_str(""), None);
    assert_eq!(SimplexOp::from_info_str("   "), None);

    // 64-byte `character (len=64) :: option` truncation boundary.
    let match_at_65 = format!("initial{}x", " ".repeat(57));
    assert_eq!(
        SimplexOp::from_info_str(&match_at_65),
        Some(SimplexOp::Initial)
    );
    let fail_at_64 = format!("initial{}x", " ".repeat(56));
    assert_eq!(SimplexOp::from_info_str(&fail_at_64), None);
    let spaces_then_tok = format!("{}initial", " ".repeat(64));
    assert_eq!(SimplexOp::from_info_str(&spaces_then_tok), None);
}
