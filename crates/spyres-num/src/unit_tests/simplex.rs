// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests for `simplex.rs`.

use crate::simplex::*;
use crate::NumError;

/// A zero seed is upstream's `R8_UNIFORM_01 - Fatal error!` and
/// `I4_UNIFORM - Fatal error!` stop (`num/private/mod_random.f90:175-180,
/// 354-359`): an error, with the seed left at 0 (#660).
#[test]
fn zero_seed_is_an_error_in_every_uniform_generator() {
    let mut seed = 0_i32;
    assert!(r8_uniform_01(&mut seed).is_err());
    assert_eq!(seed, 0);
    assert!(i4_uniform(1, 10, &mut seed).is_err());
    assert!(perm_uniform(4, &mut seed).is_err());
    assert_eq!(seed, 0);
}

/// `nm_simplex` with `adaptive_random_search` reaches `r8_uniform_01`
/// once a contraction fails; with `seed = 0` that is an error, not a
/// substituted seed (#660).
#[test]
fn adaptive_random_search_with_zero_seed_errors() {
    let cfg = SimplexConfig {
        adaptive_random_search: true,
        seed: 0,
        ..SimplexConfig::default()
    };
    let res =
        nm_simplex(2, &[0.0, 0.0], &[1.0, 1.0], &[0.5, 0.5], &cfg, |_| Ok(1.0));
    assert!(
        matches!(res, Err(NumError::InvalidParameter(m)) if m.contains("SEED = 0")),
        "{res:?}"
    );
}

#[test]
fn nm_simplex_with_op_emits_upstream_operation_codes() {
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
        let mut trace = Vec::new();
        let cfg = SimplexConfig {
            max_iters: 1,
            max_evals: 10,
            x_tol: 1.0e-12,
            adaptive_random_search: ars,
            seed: 107_461_921,
            ..SimplexConfig::default()
        };
        let _ = nm_simplex_with_op(1, &[0.0], &[4.0], &[1.0], &cfg, |x, op| {
            trace.push((x[0], op));
            let val = fvals
                .iter()
                .find(|(pt, _)| (pt - x[0]).abs() < 1.0e-12)
                .map_or(100.0, |&(_, v)| v);
            Ok(val)
        })
        .expect("1D oracle completes");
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
