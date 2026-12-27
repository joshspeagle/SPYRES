// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's merge decision alone ([`spyres_next_star::mesa_plan::Merges`],
//! `#2225`) against values worked by hand from `pick_new_points` and
//! `pick1_dq` (`star/private/mesh_plan.f90:600-880, 1081-1245`).
//!
//! Every mesh here is made of cells whose fractions of the star are powers
//! of two, with one mesh function equal to 8 times the cell centre's
//! fraction and `delta_gval_max = 1`, so that every step of the walk is
//! exact and the expected counts follow from the Fortran line by line
//! (the first case takes the function flat).
//! Each case decides the new cell that starts at the outer face of old
//! cell 2 (1-based; index 1 here), below a new cell of `1/8`.

use spyres_next_star::mesa_plan::{Merges, PlanInput};

/// A planner input over cells `dq` (surface first; the centre cell is
/// given the rest of 1) with one mesh function `g`, `ns` species of
/// mass fractions `xa` (cell-major), no convective boundary and no radius
/// rule.
fn input(
    dq: &[f64],
    g: &[f64],
    xa: &[f64],
    ns: usize,
    max_dq: f64,
    merge_cells: usize,
) -> PlanInput {
    let nz = dq.len();
    let r: Vec<f64> = (0..nz).map(|k| 1.0 - k as f64 / nz as f64).collect();
    PlanInput {
        dq: dq.to_vec(),
        gvals: vec![g.to_vec()],
        is_xa: vec![false],
        is_log_t: vec![false],
        delta_gval_max: vec![1.0; nz],
        do_not_split: vec![false; nz],
        xa: xa.to_vec(),
        ns,
        convective: vec![false; nz],
        gradr_above_grada: vec![false; nz],
        min_dq_for_xa: 1e-14,
        min_dq_for_xa_convective: 1e-6,
        max_delta_x_for_merge: 0.1,
        ln_r: r.iter().map(|v| v.ln()).collect(),
        r,
        r_center: 0.0,
        csound: vec![0.0; nz],
        min_dlnr: 0.0,
        min_dr_div_cs: -1.0,
        min_dr_div_drstar: -1.0,
        merge_if_dlnr_too_small: false,
        merge_if_dr_div_cs_too_small: false,
        merge_if_dr_div_drstar_too_small: false,
        min_dq: 1e-14,
        min_dq_for_split: 1e-14,
        min_dq_for_log_t: 1e-14,
        max_dq,
        max_ratio: 2.5,
        max_center_cell_dq: 1e-7,
        max_surface_cell_dq: 1e-12,
        min_surface_cell_dq: 1e-99,
        max_num_subcells: 2,
        max_num_merge_cells: merge_cells,
        max_num_merge_surface_cells: 2,
        max_allowed_nz: 0,
    }
}

/// `dq` with the centre cell's share, and the function 8 times each
/// cell centre's fraction from the surface.
fn mesh(cells: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut dq = cells.to_vec();
    dq.push(1.0 - cells.iter().sum::<f64>());
    let mut x = 0.0;
    let g = dq
        .iter()
        .map(|d| {
            let c = x + 0.5 * d;
            x += d;
            8.0 * c
        })
        .collect();
    (dq, g)
}

fn count(inp: &PlanInput) -> usize {
    Merges::new(inp)
        .expect("old mesh")
        .count(1, 0.125, 3)
        .expect("decision")
}

/// A flat function allows `pick1_dq` up to `next_dq_max = 2.5/8`, which it
/// passes by whole cells to `3/8`; `round_off_xq` then adds half a cell
/// because the end falls on a face (`i = max(floor(0), 1)`), so the step is
/// `7/16`. With `max_dq = 0.3` it is cut to whole cells within `max_dq`,
/// two cells (`1/4`), and then, being above 1.5 cells, to `0.9` of that:
/// the pair (`1/4`, below `max_dq`) is not merged. That is MESA's quirk:
/// under the cap a pair merges only when three cells fit in `max_dq`.
/// With `max_dq = 0.4` the cut leaves three cells (`3/8`), `0.9` of which
/// still passes the second face: the pair merges. Without the cap and with
/// `max_num_merge_cells = 3`, `0.9 * 7/16` passes three faces.
#[test]
fn a_flat_function_merges_a_pair_only_when_three_cells_fit_in_max_dq() {
    let (dq, g) = mesh(&[1.0 / 16.0, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125]);
    let g = vec![0.0; g.len()];
    let xa = vec![1.0; dq.len()];
    assert_eq!(count(&input(&dq, &g, &xa, 1, 0.3, 2)), 1, "max_dq 0.3");
    assert_eq!(count(&input(&dq, &g, &xa, 1, 0.4, 2)), 2, "max_dq 0.4");
    assert_eq!(count(&input(&dq, &g, &xa, 1, 1.0, 3)), 3, "three cells");
}

/// A pair of `1/16` cells followed by a `1/4` cell: the function steps by
/// `0.5` to the second centre and by `1.75` to the third, so the window of
/// `+-1` about the first centre ends `0.025` into the second cell
/// (`find0`), which `round_off_xq` takes to half of it: the step is
/// `3/32`, not above `1.5` cells, and ends before the second face. The
/// pair is not merged. The same pair followed by `1/16` cells reaches the
/// third centre exactly (`1.0`, inside the window), stops at the second
/// face, and gains half a cell: `5/32`, cut to `0.9` of itself, passes the
/// second face, and the pair merges.
#[test]
fn a_small_pair_before_a_large_cell_is_not_merged_and_before_small_cells_is() {
    let (dq, g) =
        mesh(&[1.0 / 16.0, 1.0 / 16.0, 1.0 / 16.0, 0.25, 0.125, 0.125]);
    let xa = vec![1.0; dq.len()];
    assert_eq!(
        count(&input(&dq, &g, &xa, 1, 1.0, 2)),
        1,
        "large cell below"
    );
    let (dq, g) = mesh(&[
        1.0 / 16.0,
        1.0 / 16.0,
        1.0 / 16.0,
        1.0 / 16.0,
        1.0 / 16.0,
        0.125,
        0.125,
    ]);
    let xa = vec![1.0; dq.len()];
    assert_eq!(
        count(&input(&dq, &g, &xa, 1, 1.0, 2)),
        2,
        "small cells below"
    );
}

/// The merging pair of the last case, with the second cell's composition
/// `0.2` away from the first's: the merge block at that face
/// (`max_delta_x_for_merge = 0.1`, `mesh_plan.f90:785-797`) stops the
/// merge.
#[test]
fn a_composition_step_between_the_pair_blocks_the_merge() {
    let (dq, g) = mesh(&[
        1.0 / 16.0,
        1.0 / 16.0,
        1.0 / 16.0,
        1.0 / 16.0,
        1.0 / 16.0,
        0.125,
        0.125,
    ]);
    let mut xa: Vec<f64> = (0..dq.len()).flat_map(|_| [0.7, 0.3]).collect();
    // Old cell 3 (1-based), the second of the pair.
    xa[4] = 0.5;
    xa[5] = 0.5;
    assert_eq!(count(&input(&dq, &g, &xa, 2, 1.0, 2)), 1);
}

/// A pair of `1/16` cells followed by a `1/64` cell, with the function
/// stepping `0.5` and `0.8125` to the next two centres and `1.8125` to the
/// one after: the window ends `3/1024` into the small cell, which
/// `round_off_xq` takes to half of it, so the step is `1/8 + 1/128`, just
/// above the pair. Being above 1.5 cells, it is cut to `0.9` of itself,
/// below the pair's second face ("to avoid split-merge flip-flops"): no
/// merge.
#[test]
fn a_step_just_above_the_pair_is_cut_below_it_by_the_flip_flop_margin() {
    let (dq, g) =
        mesh(&[1.0 / 16.0, 1.0 / 16.0, 1.0 / 16.0, 1.0 / 64.0, 0.25, 0.125]);
    let xa = vec![1.0; dq.len()];
    assert_eq!(count(&input(&dq, &g, &xa, 1, 1.0, 2)), 1);
}
