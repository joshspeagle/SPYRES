// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle for MESA's `convective_bdy` mesh function (`#2225`, `#241`):
//! [`conv_bdy_values`] with MESA's reading of the neighbour flag
//! ([`NeighbourFlag::MesaSlot`]) against the frozen engine's column
//! (`set_mesh_function_data_with_controls`, `do_conv_bdy`,
//! `star/private/mesh_functions.f90:277-305`), bit for bit, on the frozen
//! 4 Msun ZAMS model with three convective shells laid in its envelope;
//! [`convective_boundary_faces`] against the frozen
//! `locate_convection_boundaries` (`mix_info.f90:532-788`) on the same
//! classes; and the engine's rule ([`NeighbourFlag::Own`]), which gives
//! each boundary's weight to the cell below a top boundary and above a
//! bottom one.
//!
//! With the frozen model's other default mesh functions the
//! `convective_bdy` function is third in MESA's list
//! (`mesh_functions.f90:94-180`), so MESA takes the flag of the third
//! boundary for every boundary, and the engine differs at the boundaries
//! whose own flag is the other one.

#![allow(clippy::float_cmp)]

mod frozen_table;

use frozen_table::{bits, class_of, zams_4m};
use spyres_const::{MixingType, SECYER};
use spyres_next_star::mixinfo::convective_boundary_faces;
use spyres_next_star::mlt::MixClass;
use spyres_next_star::remesh::{
    conv_bdy_values, ConvBdyFunction, NeighbourFlag,
};
use spyres_star::mesh::functions::{
    num_mesh_functions_with_controls, set_mesh_function_data_with_controls,
};
use spyres_star::mix::mix_info::locate_convection_boundaries;
use spyres_star::StarModel;

/// The frozen model with convective shells laid from a third of the way in
/// outwards: three runs of 8 convective faces, 3 unmixed faces apart.
fn model() -> StarModel {
    let mut m = zams_4m();
    let nz = m.nz;
    let mut k = nz / 3;
    for _ in 0..3 {
        for _ in 0..8 {
            assert_eq!(
                m.mixing_type[k],
                MixingType::NoMixing,
                "face {k} taken"
            );
            m.mixing_type[k] = MixingType::ConvectiveMixing;
            k -= 1;
        }
        k -= 3;
    }
    locate_convection_boundaries(&mut m).expect("frozen locate");
    m
}

/// The frozen column of the `convective_bdy` function of `m` with `f`, and
/// its 1-based place in the list of functions.
fn frozen_column(m: &StarModel, f: &ConvBdyFunction) -> (Vec<f64>, usize) {
    let mut mw = m.controls.mix_wind.clone();
    mw.convective_bdy_weight = f.weight;
    mw.convective_bdy_dq_limit = f.dq_limit;
    mw.convective_bdy_min_dt_yrs = f.min_dt_yrs;
    let n = num_mesh_functions_with_controls(m, &mw).expect("count");
    let data = set_mesh_function_data_with_controls(m, &mw, n).expect("data");
    let j = data
        .names
        .iter()
        .position(|s| s == "convective_bdy")
        .expect("convective_bdy column");
    (data.column(j, m.nz).to_vec(), j + 1)
}

/// MESA's `top_conv_bdy(:)` of `m`: the boundaries' flags, `false` up to
/// the array's size.
fn top_array(m: &StarModel) -> Vec<bool> {
    let mx = &m.aux.mixing;
    let mut a = mx.top_conv_bdy.clone();
    a.resize(mx.conv_bdy_capacity.max(a.len()), false);
    a
}

#[test]
fn the_convective_bdy_function_with_mesas_flag_reading_gives_the_frozen_column()
{
    let mut m = model();
    let nz = m.nz;
    let mx = m.aux.mixing.clone();
    let mut bare = zams_4m();
    locate_convection_boundaries(&mut bare).expect("frozen locate");
    let n_bare = bare.aux.mixing.conv_bdy_loc.len();
    assert_eq!(mx.conv_bdy_loc.len(), n_bare + 6, "three shells added");

    // The boundaries from the classes alone, as the frozen locate finds them.
    let class: Vec<MixClass> =
        m.mixing_type.iter().map(|t| class_of(*t)).collect();
    let (loc, top) = convective_boundary_faces(&class);
    assert_eq!(loc, mx.conv_bdy_loc, "conv_bdy_loc");
    assert_eq!(top, mx.top_conv_bdy[..loc.len()], "top_conv_bdy");

    // A dq limit between the boundary cells' dq, so that some count and
    // some do not.
    let mut dqs: Vec<f64> = loc.iter().map(|&k| m.dq[k]).collect();
    dqs.sort_by(f64::total_cmp);
    let mid = 0.5 * (dqs[3] + dqs[4]);
    let skipped = loc.iter().filter(|&&k| m.dq[k] < mid).count();
    assert!(skipped > 0 && skipped < loc.len(), "{skipped} skipped");

    let tops = top_array(&m);
    let dt_long = m.dt;
    for (dq_limit, dt_yrs) in [(3e-5, 1e3), (mid, 1e3), (3e-5, 1e-4)] {
        let f = ConvBdyFunction {
            weight: 7.5,
            dq_limit,
            min_dt_yrs: 1e-3,
        };
        m.dt = dt_yrs * SECYER;
        let (col, slot) = frozen_column(&m, &f);
        let ours = conv_bdy_values(
            &f,
            m.dt,
            &m.dq,
            &loc,
            &top,
            NeighbourFlag::MesaSlot {
                top_conv_bdy: &tops,
                slot,
            },
        )
        .expect("values");
        assert_eq!(
            bits(&ours),
            bits(&col),
            "dq_limit {dq_limit:e}, dt {dt_yrs:e} yr"
        );
        if dt_yrs < f.min_dt_yrs {
            assert!(col.iter().all(|v| *v == 0.0), "off after a short step");
        } else {
            assert!(col[nz - 1] > 0.0, "the column steps");
        }
    }
    m.dt = dt_long;
}

#[test]
fn the_engines_rule_weights_the_cell_below_a_top_and_above_a_bottom_boundary() {
    let m = model();
    let nz = m.nz;
    let class: Vec<MixClass> =
        m.mixing_type.iter().map(|t| class_of(*t)).collect();
    let (loc, top) = convective_boundary_faces(&class);
    let f = ConvBdyFunction {
        weight: 7.5,
        dq_limit: 0.0,
        min_dt_yrs: 1e-3,
    };
    let own = conv_bdy_values(&f, m.dt, &m.dq, &loc, &top, NeighbourFlag::Own)
        .expect("values");
    // The weights per cell, from the summed column.
    let w: Vec<f64> = (0..nz)
        .map(|k| if k == 0 { own[0] } else { own[k] - own[k - 1] })
        .collect();
    let mut expected = vec![0.0; nz];
    for (j, &k) in loc.iter().enumerate() {
        expected[k] = 7.5;
        expected[if top[j] { k + 1 } else { k - 1 }] = 7.5;
    }
    assert_eq!(w, expected, "boundary cells and their own neighbours");
    // MESA's reading (the flag at the function's place) differs at the
    // boundaries whose own flag is the other one.
    let tops = top_array(&m);
    let (_, slot) = frozen_column(&m, &f);
    let differ = top.iter().filter(|t| **t != tops[slot - 1]).count();
    assert!(
        differ > 0,
        "some boundary's own flag differs from slot {slot}"
    );
    let mesa = conv_bdy_values(
        &f,
        m.dt,
        &m.dq,
        &loc,
        &top,
        NeighbourFlag::MesaSlot {
            top_conv_bdy: &tops,
            slot,
        },
    )
    .expect("values");
    assert_ne!(bits(&own), bits(&mesa), "the departure shows");
}

#[test]
fn mesas_flag_reading_past_the_array_is_an_error() {
    let m = model();
    let class: Vec<MixClass> =
        m.mixing_type.iter().map(|t| class_of(*t)).collect();
    let (loc, top) = convective_boundary_faces(&class);
    let tops = top_array(&m);
    let f = ConvBdyFunction {
        weight: 1.0,
        dq_limit: 0.0,
        min_dt_yrs: 0.0,
    };
    let e = conv_bdy_values(
        &f,
        m.dt,
        &m.dq,
        &loc,
        &top,
        NeighbourFlag::MesaSlot {
            top_conv_bdy: &tops,
            slot: tops.len() + 1,
        },
    );
    assert!(e.is_err(), "{e:?}");
}
