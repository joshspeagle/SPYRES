use super::*;

#[test]
fn mixture_fk_cuts_names_to_four_characters_and_normalises() {
    let fk = mixture_fk([
        ("h1", 1.0, 0.5),
        ("he3", 3.0, 0.1),
        ("he4", 4.0, 0.4),
        ("fe56x", 2.0, 0.2),
    ]);
    // he3 has no slot; "fe56x" is cut to "fe56".
    let sum = 0.5 + 0.1 + 0.1;
    assert_eq!(fk[0], 0.5 / sum);
    assert_eq!(fk[1], 0.1 / sum);
    assert_eq!(fk[15], 0.1 / sum);
    assert_eq!(fk.iter().filter(|&&v| v != 0.0).count(), 3);
}

#[test]
fn maxval_skips_nan_and_masked_entries() {
    let nan = f64::NAN;
    assert_eq!(maxval_masked(&[1.0, nan, 3.0], &[true; 3]), 3.0);
    assert_eq!(maxval_masked(&[nan, 2.0, nan], &[true; 3]), 2.0);
    assert!(maxval_masked(&[nan, nan], &[true; 2]).is_nan());
    assert_eq!(maxval_masked(&[5.0, 1.0], &[false, true]), 1.0);
    assert_eq!(maxval_masked(&[5.0, 1.0], &[false, false]), -f64::MAX);
    assert_eq!(
        maxval_masked(&[f64::INFINITY, 1.0], &[true, true]),
        f64::INFINITY
    );
}

#[test]
fn minloc_takes_first_minimum_and_skips_nan() {
    assert_eq!(minloc(&[3.0, 1.0, 1.0, 2.0]), 1);
    assert_eq!(minloc(&[f64::NAN, 2.0, 1.0]), 2);
    assert_eq!(minloc(&[f64::NAN, f64::NAN]), 0);
}

#[test]
fn rel_change_of_first_call_is_minus_huge_and_zero_sum_rule() {
    let fk = [1.0 / 17.0; NEL];
    assert_eq!(rel_change(&fk, &[0.0; NEL]), -f64::MAX);
    assert_eq!(rel_change(&fk, &fk), 0.0);
}

#[test]
fn cells_outside_nzm_are_an_explicit_error() {
    assert!(matches!(cell_index(0), Err(OpMonoError::Unset(_))));
    assert!(matches!(cell_index(NZM + 1), Err(OpMonoError::Unset(_))));
    assert_eq!(cell_index(NZM).unwrap(), NZM - 1);
    let state = MombargKap::new();
    assert!(matches!(state.cell(3001), Err(OpMonoError::Unset(_))));
}

#[test]
fn fk_pcg_and_lkap_ross_pcg_start_zeroed_matching_kap_lib() {
    let state = MombargKap::new();
    assert_eq!(state.fk_pcg(), [0.0; NEL]);
    assert!(state.lkap_ross_pcg().is_none());
}

/// `call_compute_kappa_mombarg` at cell 3001 (and 0) returns an explicit
/// error before touching the cache or the grid (`#905`).
#[test]
fn call_at_cell_3001_is_an_explicit_error_naming_905() {
    use std::io::BufReader;

    use crate::op_mono::master_grid::{read_master_grid, Dims};

    // A 1-element, 1-point, 1-frequency grid: never read here.
    let record = format!(
        "{:02} {:03} {:03} {:>14} {:>14} {:>12} {:>13}",
        1,
        140,
        14,
        "001.0000000000",
        "001.0000000000",
        "1.000000e+00",
        "-1.000000e+99"
    );
    let dims = Dims {
        nel: 1,
        np: 1,
        nptot: 1,
    };
    let grid =
        read_master_grid(BufReader::new(record.as_bytes()), dims).unwrap();
    let state = MombargKap::new();
    let fk = [1.0 / 17.0; NEL];
    for k in [3001, 0] {
        let err = state
            .call_compute_kappa_mombarg(
                &grid,
                &KapConfig::default(),
                k,
                &fk,
                5.0,
                -6.0,
                1.0,
            )
            .unwrap_err();
        match err {
            OpMonoError::Unset(msg) => {
                assert!(msg.contains("#905"), "{msg}");
                assert!(msg.contains(&format!("k = {k}")), "{msg}");
            }
            other => panic!("expected Unset, got {other:?}"),
        }
    }
}

/// A regular (ite, jne) lattice with `ite` in 4..=40 step 2 and `jne` in
/// 10..=60 step 2: the stencil is the 4x4 block around the cell.
fn lattice() -> (Vec<i32>, Vec<i32>, Vec<f64>, Vec<f64>) {
    let mut ite = Vec::new();
    let mut jne = Vec::new();
    for t in (4..=40).step_by(2) {
        for j in (10..=60).step_by(2) {
            ite.push(t);
            jne.push(j);
        }
    }
    let log_t = ite.iter().map(|&t| 0.025 * f64::from(t)).collect();
    let log_rho = jne.iter().map(|&j| 0.25 * f64::from(j) - 10.0).collect();
    (ite, jne, log_t, log_rho)
}

#[test]
fn stencil_brackets_an_interior_cell() {
    let (ite, jne, lt, lr) = lattice();
    // Nearest point ite = 20 (logT 0.5), jne = 30 (logRho -2.5), below
    // and left of the cell: (ii_min, jj_min) = (2, 2).
    let st = select_stencil(
        StencilRule::Compute,
        7,
        &ite,
        &jne,
        &lt,
        &lr,
        0.51,
        -2.4,
    )
    .unwrap();
    assert_eq!(st.tries, 1);
    assert_eq!(st.log_t[1][1], 0.025 * 20.0);
    assert_eq!(st.log_rho[1][1], -2.5);
    assert_eq!(st.log_t[0][0], 0.025 * 18.0);
    assert_eq!(st.log_t[3][3], 0.025 * 24.0);
    assert_eq!(st.log_rho[0][3], 0.25 * 34.0 - 10.0);
}

#[test]
fn stencil_at_the_edge_shifts_and_gives_up_like_upstream() {
    let (ite, jne, lt, lr) = lattice();
    // Next to the low-jne edge: the first pass misses jj = 1 and the
    // stencil shifts.
    let st = select_stencil(
        StencilRule::Compute,
        3,
        &ite,
        &jne,
        &lt,
        &lr,
        0.51,
        -7.4,
    )
    .unwrap();
    assert_eq!(st.tries, 2);
    // A 3x3 lattice never holds a 4x4 stencil: both routines give up.
    let (mut ite3, mut jne3) = (Vec::new(), Vec::new());
    for t in [4, 6, 8] {
        for j in [10, 12, 14] {
            ite3.push(t);
            jne3.push(j);
        }
    }
    let lt3: Vec<f64> = ite3.iter().map(|&t| 0.025 * f64::from(t)).collect();
    let lr3: Vec<f64> = jne3.iter().map(|&j| 0.25 * f64::from(j)).collect();
    for rule in [StencilRule::Compute, StencilRule::Fast] {
        let err = select_stencil(rule, 3, &ite3, &jne3, &lt3, &lr3, 0.16, 3.1)
            .unwrap_err();
        assert!(
            matches!(err, StencilFailure::CannotFindPoints(_)),
            "{err:?}"
        );
    }
}

#[test]
fn unset_ii_min_is_an_explicit_error() {
    let (ite, jne, lt, lr) = lattice();
    // Equal logT and larger logRho at the nearest point: no branch.
    let err = select_stencil(
        StencilRule::Compute,
        3,
        &ite,
        &jne,
        &lt,
        &lr,
        0.5,
        -2.51,
    )
    .unwrap_err();
    assert!(matches!(err, StencilFailure::Unset(_)), "{err:?}");
}

/// A 4x4 stencil on a regular lattice around $(\log T, \log\rho) =
/// (5.15, -5.25)$, as a successful `compute_kappa` stores it.
fn lattice_kappa(lkap_ross_cell: f64) -> ComputedKappa {
    let mut log_t_grid: Grid4 = [[0.0; 4]; 4];
    let mut log_rho_grid: Grid4 = [[0.0; 4]; 4];
    let mut lkap_ross: Grid4 = [[0.0; 4]; 4];
    let steps = [0.0, 1.0, 2.0, 3.0];
    for (ii, i) in steps.iter().enumerate() {
        for (jj, j) in steps.iter().enumerate() {
            log_t_grid[ii][jj] = 5.0 + 0.1 * i;
            log_rho_grid[ii][jj] = -6.0 + 0.5 * j;
            lkap_ross[ii][jj] = 0.3 + 0.1 * i + 0.05 * j;
        }
    }
    ComputedKappa {
        kappa: CellKappa {
            lkap_ross_cell,
            dlnkap_rad_dlnt: 0.5,
            dlnkap_rad_dlnrho: 0.25,
        },
        log_t_grid,
        log_rho_grid,
        lkap_ross,
    }
}

fn cannot_find_points() -> OpMonoError {
    OpMonoError::Ierr(1, String::from("Cannot find points for interpolation"))
}

/// Which failures of `call_compute_kappa_mombarg` the caller retries
/// (`kap/public/kap_lib.f90:816-850`). A failed `compute_kappa` (`:818-826`)
/// is the explicit `#906` error, because upstream stores `fk_old`,
/// `logT_cntr_old` and `logRho_cntr_old` on failure and that store is not
/// ported. A failed `compute_kappa_fast` (`:834-839`) and a bad value from
/// the electron conduction (`kap/private/kap_eval.f90:751-781`) leave
/// upstream's state defined and come back as `ierr`, which `get_kap` retries.
/// `interpolate_kappa` sets `ierr = 0` and has no failure path
/// (`kap/private/op_eval_mombarg.f90:1157`); its branch is reached here and
/// returns `ierr = 0`.
#[test]
fn compute_branch_failure_is_906_and_other_failures_return_ierr() {
    let cfg = KapConfig::default();
    let fk_pcg = [1.0 / 17.0; NEL];
    let mut fk = fk_pcg;
    fk[0] *= 2.0;
    let state = MombargKap::new();
    {
        let mut p = state.pcg.write().unwrap();
        p.fk_pcg = fk_pcg;
        p.lkap_ross_pcg = Some(Arc::new(vec![0.0]));
    }
    let (log_t, log_rho, zbar) = (5.15, -5.25, 1.0);
    let no_fast =
        |_: &[f64; NEL], _: &[f64]| -> Result<CellKappa, OpMonoError> {
            panic!("the fast branch is not taken when fk differs from fk_pcg")
        };

    // Compute branch: `compute_kappa` gives ierr = 1.
    let err = state
        .call_with_kernels(
            &cfg,
            1,
            &fk,
            log_t,
            log_rho,
            zbar,
            |_| Err(cannot_find_points()),
            no_fast,
        )
        .unwrap_err();
    match err {
        OpMonoError::Unset(msg) => {
            assert!(msg.contains("#906"), "{msg}");
            assert!(msg.contains("kap/public/kap_lib.f90:818-826"), "{msg}");
        }
        other => panic!("expected the #906 error, got {other:?}"),
    }

    // Compute branch that succeeds, then the interpolation branch at the
    // same cell, mixture and point.
    let r = state
        .call_with_kernels(
            &cfg,
            2,
            &fk,
            log_t,
            log_rho,
            zbar,
            |_| Ok(lattice_kappa(0.4)),
            no_fast,
        )
        .unwrap();
    assert_eq!((r.branch, r.ierr), (MombargBranch::Compute, 0));
    let r = state
        .call_with_kernels(
            &cfg,
            2,
            &fk,
            log_t,
            log_rho,
            zbar,
            |_| panic!("the cell cache is current: no compute_kappa"),
            no_fast,
        )
        .unwrap();
    assert_eq!((r.branch, r.ierr), (MombargBranch::Interpolate, 0));

    // Electron conduction: a non-finite radiative opacity makes `kap` bad,
    // so `combine_rad_with_conduction` returns ierr = -1 with the state
    // defined.
    assert!(cfg.include_electron_conduction);
    let r = state
        .call_with_kernels(
            &cfg,
            3,
            &fk,
            log_t,
            log_rho,
            zbar,
            |_| Ok(lattice_kappa(f64::NAN)),
            no_fast,
        )
        .unwrap();
    assert_eq!((r.branch, r.ierr), (MombargBranch::Compute, -1));

    // Fast branch: `fk == fk_pcg`, and `compute_kappa_fast` gives ierr = 1.
    let err = state
        .call_with_kernels(
            &cfg,
            4,
            &fk_pcg,
            log_t,
            log_rho,
            zbar,
            |_| panic!("the compute branch is not taken when fk == fk_pcg"),
            |_, _| Err(cannot_find_points()),
        )
        .unwrap_err();
    assert!(matches!(err, OpMonoError::Ierr(1, _)), "{err:?}");
}
