// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `search/methods.rs`.

use crate::inlist::controls::{AsteroSearchControls, AsteroSearchParam};
use crate::search::methods::build_scan_grid_params;

fn param(
    vary: bool,
    first: f64,
    min: f64,
    max: f64,
    delta: f64,
) -> AsteroSearchParam {
    AsteroSearchParam {
        vary,
        first,
        min,
        max,
        delta,
    }
}

/// `astero/test_suite/fast_scan_grid/inlist_astero_search_controls`
/// at MESA 26.4.1: `initial_mass` (index 1) and `alpha` (index 5) vary.
#[test]
fn scan_grid_varies_the_lowest_param_index_fastest() {
    let mut ctrl = AsteroSearchControls::default();
    let set = [
        (0, "initial_mass", param(true, 1.0, 0.99, 1.01, 0.02)),
        (1, "initial_Y", param(false, 0.267, 0.24, 0.30, 0.01)),
        (2, "initial_FeH", param(false, 0.0, 0.0, 0.17, 0.03)),
        (4, "alpha", param(true, 1.8, 1.7, 1.9, 0.2)),
        (7, "f_ov", param(false, 0.015, 0.0, 0.03, 0.0)),
    ];
    for (i, name, p) in set {
        ctrl.param_names[i] = String::from(name);
        ctrl.indexed_params[i] = p;
    }
    let grid = build_scan_grid_params(&ctrl);
    let got: Vec<(f64, f64)> =
        grid.iter().map(|p| (p.initial_mass, p.alpha)).collect();
    // `min + delta` by repeated addition, as upstream does.
    let (m1, a1) = (0.99 + 0.02, 1.7 + 0.2);
    assert_eq!(got, vec![(0.99, 1.7), (m1, 1.7), (0.99, a1), (m1, a1)]);
    assert!(grid.iter().all(|p| p.initial_y == 0.267 && p.f_ov == 0.015));
}

/// `do_param` exits before the first evaluation when `min_param`
/// exceeds `max_param + 1d-6`, so the grid is empty.
#[test]
fn scan_grid_with_min_above_max_has_no_points() {
    let mut ctrl = AsteroSearchControls::default();
    ctrl.param_names[0] = String::from("initial_mass");
    ctrl.indexed_params[0] = param(true, 1.0, 1.2, 1.0, 0.1);
    assert!(build_scan_grid_params(&ctrl).is_empty());
}

#[test]
fn checked_active_search_params_errors_when_min_ge_max_and_bobyqa_param_unclamped(
) {
    use crate::search::methods::checked_active_search_params;
    use crate::search::powell_grid::map_bobyqa_param;

    let mut ctrl = AsteroSearchControls::default();
    ctrl.param_names[0] = String::from("alpha");
    ctrl.indexed_params[0] = param(true, 1.8, 2.0, 1.5, 0.1);
    assert!(checked_active_search_params(&ctrl).is_err());

    // NEWUOA can evaluate outside `[-1, 1]`; `bobyqa_param` must not clamp `u`.
    assert!(
        (map_bobyqa_param(2.0, 1.0, 0.8, 1.4) - (1.0 + 2.0 * 0.4)).abs()
            < 1.0e-14
    );
    assert!(
        (map_bobyqa_param(-2.0, 1.0, 0.8, 1.4) - (1.0 - 2.0 * 0.2)).abs()
            < 1.0e-14
    );
}
