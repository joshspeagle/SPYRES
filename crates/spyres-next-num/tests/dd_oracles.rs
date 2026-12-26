// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle tests comparing [`spyres_next_num::dd::Dd`] and [`AccurateSum`]
//! against frozen [`spyres_math::Quad`] (`#2205`, G12 Step 2a).

use spyres_math::Quad;
use spyres_next_num::dd::{AccurateSum, Dd};

const DD_REL_TOL: f64 = 1.0e-30;
const F64_REL_TOL: f64 = 1.0e-15;

fn assert_dd_matches_quad(label: &str, got: Dd, want: Quad) {
    let g_q = Quad::from(got.hi) + Quad::from(got.lo);
    if want == Quad::ZERO {
        assert!(g_q == Quad::ZERO, "{label}: got={g_q:?}, expected zero");
        return;
    }
    let rel = ((g_q - want) / want).abs().to_f64();
    assert!(
        rel <= DD_REL_TOL,
        "{label}: dd rel={rel:.3e} > {DD_REL_TOL:.3e}"
    );
    let f_got = got.to_f64();
    let f_want = want.to_f64();
    let f_rel = (f_got - f_want).abs() / f_want.abs();
    assert!(
        f_rel <= F64_REL_TOL,
        "{label}: f64 got={f_got:.17e}, want={f_want:.17e}, rel={f_rel:.3e}"
    );
}

#[test]
fn dd_basic_ops_match_quad_to_1e30() {
    let pairs = [
        (1.0e-2_f64, 1.0e-12_f64),
        (1.988_409_870_698_051e33, -1.234_567_890_123_456e21),
        (3.25e0, 2.75e0),
        (-1.25e17, 7.812_5e-9),
        (0.0, 42.0),
        (-7.5, 0.0),
    ];
    for (a, b) in pairs {
        let (da, db) = (Dd::from_f64(a), Dd::from_f64(b));
        let (qa, qb) = (Quad::from(a), Quad::from(b));
        assert_dd_matches_quad(&format!("add {a:e}+{b:e}"), da + db, qa + qb);
        assert_dd_matches_quad(&format!("sub {a:e}-{b:e}"), da - db, qa - qb);
        assert_dd_matches_quad(&format!("mul {a:e}*{b:e}"), da * db, qa * qb);
        if b != 0.0 {
            assert_dd_matches_quad(
                &format!("div {a:e}/{b:e}"),
                da / db,
                qa / qb,
            );
        }
        assert_dd_matches_quad(&format!("neg {a:e}"), -da, -qa);
        assert_dd_matches_quad(&format!("abs {a:e}"), da.abs(), qa.abs());
    }
    assert!((Dd::ONE / Dd::ZERO).to_f64().is_infinite());
    assert!((Dd::ZERO / Dd::ZERO).to_f64().is_nan());
    assert!(Dd::from_f64(-1.0) < Dd::ZERO);
    assert_eq!(Dd::from_f64(-1.0).min(Dd::ONE), Dd::from_f64(-1.0));
    assert_eq!(Dd::from_f64(-1.0).max(Dd::ONE), Dd::ONE);
}

#[test]
fn dd_catastrophic_cancellation_preserves_small_term() {
    let big = 1.0e-2_f64;
    let small = 1.234_567_890_123_456_7e-12_f64;
    let tiny = 9.876_543_210_987_654e-22_f64;

    // Two-term cancellation stays accurate to full Dd (~106-bit) precision.
    let got2 = (Dd::from_f64(big) + Dd::from_f64(small)) - Dd::from_f64(big);
    let want2 = (Quad::from(big) + Quad::from(small)) - Quad::from(big);
    assert_dd_matches_quad("cancel_big_small", got2, want2);

    // Three-term cancellation across 20 decades beats f64 by ~1e18 (limited
    // by ulp(Dd(big)) / small ~ 1e-22 because Quad holds 113 bits vs Dd 106).
    let got3 = (Dd::from_f64(big) + Dd::from_f64(small) + Dd::from_f64(tiny))
        - Dd::from_f64(big);
    let want3 = (Quad::from(big) + Quad::from(small) + Quad::from(tiny))
        - Quad::from(big);
    let g_q = Quad::from(got3.hi) + Quad::from(got3.lo);
    let rel3 = ((g_q - want3) / want3).abs().to_f64();
    assert!(rel3 <= 1.0e-22, "cancel_big_small_tiny: dd rel={rel3:.3e}");
    let f_rel3 = (got3.to_f64() - want3.to_f64()).abs() / want3.to_f64().abs();
    assert!(
        f_rel3 <= F64_REL_TOL,
        "cancel_big_small_tiny: f64 rel={f_rel3:.3e}"
    );
}

#[test]
fn accurate_sum_handles_mixed_sign_long_cancellation_and_rsub() {
    let mut acc = AccurateSum::ZERO;
    let mut q_exact = Quad::ZERO;
    let mut plain = 0.0_f64;
    // Large offsetting term (1e12) plus tail down to 1e-12 spans 24 decades:
    // plain f64 loses >12 digits while AccurateSum preserves full f64 + ~1e-28
    // Dd agreement against Quad (both well within 106/113-bit significands).
    let big = 1.0e12_f64;
    let tail = [
        1.5_f64,
        -0.25,
        1.0e-4,
        3.0e-8,
        -7.0e-10,
        1.234_567_890_123_456e-12,
    ];
    acc += Dd::from_f64(big);
    q_exact += Quad::from(big);
    plain += big;
    for (i, &v) in tail.iter().enumerate() {
        let s = if i % 2 == 0 { v } else { -v };
        acc = acc + s;
        q_exact += Quad::from(s);
        plain += s;
    }
    acc -= Dd::from_f64(big);
    q_exact -= Quad::from(big);
    plain -= big;
    // Verify plain f64 actually lost precision here, while AccurateSum keeps
    // full f64 precision and tracks 113-bit Quad within Dd's ~106-bit bound
    // (1e12 * 2^-106 / 1.25 ~ 1e-20; measured ~3.1e-23).
    let plain_rel = (plain - q_exact.to_f64()).abs() / q_exact.to_f64().abs();
    assert!(
        plain_rel > 1.0e-5,
        "plain f64 unexpectedly accurate: {plain_rel:.3e}"
    );
    let g_q = Quad::from(acc.value().hi) + Quad::from(acc.value().lo);
    let rel = ((g_q - q_exact) / q_exact).abs().to_f64();
    assert!(rel <= 1.0e-20, "long_cancel: dd rel={rel:.3e} > 1.000e-20");
    let f_rel = (acc.value().to_f64() - q_exact.to_f64()).abs()
        / q_exact.to_f64().abs();
    assert!(f_rel <= F64_REL_TOL, "long_cancel: f64 rel={f_rel:.3e}");

    // Check rsub = op1 - acc matches both op1 - acc.value() to 1e-30 and Quad
    // within Dd's ~106-bit bound (~7.3e-23).
    let op1 = Dd::from_f64(2.5);
    let rsub_val = acc.rsub(op1).value();
    let rsub_direct = op1 - acc.value();
    assert_dd_matches_quad(
        "rsub_self",
        rsub_val,
        Quad::from(rsub_direct.hi) + Quad::from(rsub_direct.lo),
    );
    let q_rsub = Quad::from(2.5) - q_exact;
    let g_rsub = Quad::from(rsub_val.hi) + Quad::from(rsub_val.lo);
    let rsub_rel = ((g_rsub - q_rsub) / q_rsub).abs().to_f64();
    assert!(
        rsub_rel <= 1.0e-20,
        "rsub: dd rel={rsub_rel:.3e} > 1.000e-20"
    );
    let rsub_f_rel =
        (rsub_val.to_f64() - q_rsub.to_f64()).abs() / q_rsub.to_f64().abs();
    assert!(rsub_f_rel <= F64_REL_TOL, "rsub: f64 rel={rsub_f_rel:.3e}");
}
