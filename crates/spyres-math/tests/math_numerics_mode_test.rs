// SPDX-License-Identifier: GPL-3.0-or-later
//! Dedicated integration-test binary for `NumericsMode::Fast` switching
//! (`#210`), isolated from `tests/math` so process-wide `ACTIVE_MODE` updates
//! never race with strict-mode bit-identity tests.

use spyres_math::{
    expm1, fma, log1p, numerics_mode, tanh, try_powi, with_numerics_mode,
    NumericsMode,
};

#[test]
fn test_fast_mode_dispatch_isolated_process() {
    assert_eq!(numerics_mode(), NumericsMode::Strict);
    let eps = f64::from_bits(0x3cb0_0000_0000_0000); // 2^-52
    let a = 1.0 + eps;
    let b = 1.0 - eps;

    with_numerics_mode(NumericsMode::Fast, || {
        assert_eq!(numerics_mode(), NumericsMode::Fast);
        assert!(try_powi(-1.0, i32::MIN).is_err());
        assert_eq!(fma(a, b, -1.0), -(eps * eps));
        assert_eq!((tanh(750.0) - 1.0).abs(), 0.0);
        assert!((log1p(1.0e-16) - 1.0e-16).abs() < 1.0e-30);
        assert!((expm1(1.0e-16) - 1.0e-16).abs() < 1.0e-30);
    });

    assert_eq!(numerics_mode(), NumericsMode::Strict);
}
