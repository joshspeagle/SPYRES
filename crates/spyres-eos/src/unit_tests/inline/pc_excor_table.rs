use super::*;
use crate::pc::excor::{excor7, excor7_analytic};
use spyres_autodiff::AutoDiffReal2VarOrder1;

#[test]
fn test_excor7_table_coefficients_finite_and_reproduce_nodes() {
    let tbl = Excor7Table::global();
    assert_eq!(tbl.vertices.len(), EXCOR7_N_LN_RS * EXCOR7_N_LN_GAME);
    for vert in &tbl.vertices {
        for c4 in &vert.coeffs {
            for &val in c4 {
                assert!(
                    !is_bad(val),
                    "EXCOR7 spline coefficient must be finite, got {val}"
                );
            }
        }
    }

    // Verify grid nodes reproduce `excor7_table_point` and spline eval matches nodes.
    for (i, j) in [(0, 0), (100, 150), (200, 350), (349, 599), (350, 600)] {
        let log_rs = EXCOR7_LOG_RS_MIN + (i as f64) * EXCOR7_DLOG_RS;
        let log_game = EXCOR7_LOG_GAME_MIN + (j as f64) * EXCOR7_DLOG_GAME;
        let rs = exp10(log_rs);
        let game = exp10(log_game);
        let direct = excor7_table_point(rs, game);
        let ev = tbl.eval(rs, game).expect("in-bounds grid node");
        for v in 0..NVALS_EXCOR7 {
            assert_eq!(tbl.node_value(i, j, v), direct[v]);
            let tol = 1.0e-12 * direct[v].abs().max(1.0);
            assert!(
                (ev.fval[v] - direct[v]).abs() <= tol,
                "node ({i}, {j}) var {v}: ev={} direct={}",
                ev.fval[v],
                direct[v]
            );
        }
    }
}

#[test]
fn test_excor7_table_derivatives_match_central_fd_and_bounds_skip() {
    // Out-of-bounds inputs return `None` (`skip = .true.`), while `NaN` falls
    // through MESA's `<` / `>` checks and clamps to box `1` (`pc_support.o:0x5023..0x5046`, `0x11cb`).
    assert!(get_excor7(1.0e-5, 1.0).is_none());
    assert!(get_excor7(2.0, 1.0).is_none());
    assert!(get_excor7(0.01, 1.0e-3).is_none());
    assert!(get_excor7(0.01, 1.0e5).is_none());
    assert!(get_excor7(0.0, 1.0).is_none());
    assert!(get_excor7(f64::INFINITY, 1.0).is_none());
    assert!(get_excor7(f64::NAN, 1.0).is_some());

    // Fallback to analytical `EXCOR7` outside table bounds.
    let rs_out = AutoDiffReal2VarOrder1 {
        val: 2.5,
        d1: [0.0, -0.8],
    };
    let game_out = AutoDiffReal2VarOrder1 {
        val: 1.5,
        d1: [-0.2, 0.5],
    };
    let got_out = excor7(rs_out, game_out);
    let ana_out = excor7_analytic(rs_out, game_out);
    assert_eq!(got_out.f.val, ana_out.f.val);
    assert_eq!(got_out.f.d1, ana_out.f.d1);
    assert_eq!(got_out.pdr.val, ana_out.pdr.val);
    assert_eq!(got_out.pdr.d1, ana_out.pdr.d1);

    // Interior bicubic spline derivatives must match central finite differences.
    let rs0 = exp10(-1.734);
    let game0 = exp10(0.847);
    let ev0 = get_excor7(rs0, game0).expect("interior point");
    let h = 1.0e-6;
    let ev_rp = get_excor7(rs0 * exp(h), game0).expect("rs+h");
    let ev_rm = get_excor7(rs0 * exp(-h), game0).expect("rs-h");
    let ev_gp = get_excor7(rs0, game0 * exp(h)).expect("game+h");
    let ev_gm = get_excor7(rs0, game0 * exp(-h)).expect("game-h");
    for k in 0..NVALS_EXCOR7 {
        let fd_rs = (ev_rp.fval[k] - ev_rm.fval[k]) / (2.0 * h);
        let fd_gm = (ev_gp.fval[k] - ev_gm.fval[k]) / (2.0 * h);
        assert!(
            (ev0.df_dln_rs[k] - fd_rs).abs()
                <= 1.0e-7 * fd_rs.abs().max(1.0e-12),
            "var {k} df/dlnRS: spline={} fd={}",
            ev0.df_dln_rs[k],
            fd_rs
        );
        assert!(
            (ev0.df_dln_game[k] - fd_gm).abs()
                <= 1.0e-7 * fd_gm.abs().max(1.0e-12),
            "var {k} df/dlnGAME: spline={} fd={}",
            ev0.df_dln_game[k],
            fd_gm
        );
    }
}
