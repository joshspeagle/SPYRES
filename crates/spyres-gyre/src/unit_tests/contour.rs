// SPDX-License-Identifier: GPL-3.0-only
//! Unit tests of the contour search pieces (`contour_path_m`,
//! `contour_map_m`) on hand-built discriminant maps. The expected values
//! follow from upstream's definitions (`gyre/gyre/src/search/
//! contour_path_m.fypp`, `contour_map_m.fypp`); the end-to-end MINMOD and
//! CONTOUR searches are checked against MESA in `tests/r2_gyre.rs`.

use crate::contour_map_m::ContourMap;
use crate::contour_path_m::ContourPath;
use crate::ext_complex::ExtC;
use crate::fcomplex::Cplx;
use crate::par::NumPar;
use crate::GyreError;

fn c(re: f64, im: f64) -> Cplx {
    Cplx::new(re, im)
}

fn path(points: &[f64], head: i32, tail: i32) -> ContourPath {
    ContourPath {
        z: points.iter().map(|&x| c(x, 0.0)).collect(),
        head_tag: head,
        tail_tag: tail,
    }
}

fn res(cp: &ContourPath) -> Vec<f64> {
    cp.z.iter().map(|w| w.re).collect()
}

#[test]
fn merging_paths_joins_and_reverses_as_each_flag_pair_says() {
    let a = path(&[1.0, 2.0], 20, 10);
    let b = path(&[3.0, 4.0], 40, 30);
    // tail of a, head of b: [b, a]
    let m = ContourPath::merge(&a, &b, true, true);
    assert_eq!(res(&m), [3.0, 4.0, 1.0, 2.0]);
    assert_eq!((m.head_tag, m.tail_tag), (20, 30));
    // tail of a, tail of b: [reverse(b), a]
    let m = ContourPath::merge(&a, &b, true, false);
    assert_eq!(res(&m), [4.0, 3.0, 1.0, 2.0]);
    assert_eq!((m.head_tag, m.tail_tag), (20, 40));
    // head of a, head of b: [a, reverse(b)]
    let m = ContourPath::merge(&a, &b, false, true);
    assert_eq!(res(&m), [1.0, 2.0, 4.0, 3.0]);
    assert_eq!((m.head_tag, m.tail_tag), (30, 10));
    // head of a, tail of b: [a, b]
    let m = ContourPath::merge(&a, &b, false, false);
    assert_eq!(res(&m), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!((m.head_tag, m.tail_tag), (40, 10));
}

#[test]
fn points_added_at_the_tail_go_first_and_retag_the_tail() {
    let mut p = ContourPath::from_point(c(1.0, 0.0), 7);
    p.add_point(c(2.0, 0.0), 8, false);
    p.add_point(c(0.5, 0.0), 6, true);
    assert_eq!(res(&p), [0.5, 1.0, 2.0]);
    assert_eq!((p.head_tag, p.tail_tag), (8, 6));
    assert_eq!(p.get_point(true).re, 0.5);
    assert_eq!(p.get_point(false).re, 2.0);
    assert!(p.check_tag(6, true) && p.check_tag(8, false));
    assert!(!p.check_tag(6, false));
}

/// A 3 x 3 map whose real part is `x - 1.5` and imaginary part `y - 1.5`
/// on the abscissae 1, 2, 3: one vertical and one horizontal zero
/// contour crossing at the centre of the middle cell... of the grid of
/// cells, at (1.5, 1.5) in cell (1, 1).
fn cross_map() -> (Vec<f64>, Vec<f64>, Vec<ExtC>) {
    let z = vec![1.0, 2.0, 3.0];
    let mut f = Vec::new();
    for &y in &z {
        for &x in &z {
            f.push(ExtC::from_cplx(c(x - 1.5, y - 1.5)));
        }
    }
    (z.clone(), z, f)
}

#[test]
fn crossing_contours_report_one_intersection_with_its_segments() {
    let (z_re, z_im, f) = cross_map();
    let mut hits = Vec::new();
    let cm =
        ContourMap::new(&z_re, &z_im, &f, &mut |a_re, b_re, a_im, b_im| {
            hits.push((a_re, b_re, a_im, b_im));
            Ok(())
        })
        .expect("map");
    assert_eq!(hits.len(), 1);
    let (a_re, b_re, a_im, b_im) = hits[0];
    // Cell (1,1): real-part code 2+4 = 6 -> segment from edge 3 to edge 1,
    // imaginary-part code 4+8 = 12 -> segment from edge 4 to edge 2.
    assert_eq!((a_re, b_re), (c(1.5, 2.0), c(1.5, 1.0)));
    assert_eq!((a_im, b_im), (c(1.0, 1.5), c(2.0, 1.5)));
    // One path per part, threading both cells along each contour.
    assert_eq!(cm.cp_re.len(), 1);
    assert_eq!(cm.cp_im.len(), 1);
    assert_eq!(cm.cp_re[0].n(), 3);
    assert_eq!(cm.cp_im[0].n(), 3);
}

#[test]
fn a_map_of_the_wrong_size_fails_check_bounds() {
    let (z_re, z_im, mut f) = cross_map();
    f.pop();
    let r = ContourMap::new(&z_re, &z_im, &f, &mut |_, _, _, _| Ok(()));
    assert!(matches!(r, Err(GyreError::Assert(_))));
}

#[test]
fn intersection_callback_errors_propagate() {
    let (z_re, z_im, f) = cross_map();
    let r = ContourMap::new(&z_re, &z_im, &f, &mut |_, _, _, _| {
        Err(GyreError::Abort("stop"))
    });
    assert_eq!(r.err(), Some(GyreError::Abort("stop")));
}

#[test]
fn saddle_cells_keep_the_shorter_segment_configuration() {
    // Corners (1,1) and (2,2) positive, (2,1) and (1,2) negative in the
    // real part: code 1 + 4 = 5, two segments. The zero crossings sit near
    // the positive corners, so pairing edges 1-4 and 2-3 cuts those corners
    // with short segments.
    let z = vec![0.0, 1.0];
    let f = vec![
        ExtC::from_cplx(c(0.1, 1.0)),
        ExtC::from_cplx(c(-0.9, 1.0)),
        ExtC::from_cplx(c(-0.9, 1.0)),
        ExtC::from_cplx(c(0.1, 1.0)),
    ];
    let cm = ContourMap::new(&z, &z, &f, &mut |_, _, _, _| Ok(())).unwrap();
    assert_eq!(cm.cp_re.len(), 2);
    let mut ends: Vec<(f64, f64)> = cm
        .cp_re
        .iter()
        .map(|p| {
            let (a, b) = (p.get_point(true), p.get_point(false));
            ((a.re - b.re).abs(), (a.im - b.im).abs())
        })
        .collect();
    ends.sort_by(|x, y| x.partial_cmp(y).unwrap());
    // Each segment joins points 0.1 from a corner on its two edges.
    for (dx, dy) in ends {
        assert!(dx < 0.2 && dy < 0.2, "long segment {dx} {dy}");
    }
    assert_eq!(cm.cp_im.len(), 0);
}

#[test]
fn an_empty_dump_template_writes_nothing() {
    let (z_re, z_im, f) = cross_map();
    let cm =
        ContourMap::new(&z_re, &z_im, &f, &mut |_, _, _, _| Ok(())).unwrap();
    let nm_p = NumPar {
        dump_contour_template: "   ".into(),
        ..NumPar::default()
    };
    cm.dump(&nm_p, 3).expect("no dump");
}

#[test]
fn the_dump_file_name_substitutes_both_index_forms() {
    let (z_re, z_im, f) = cross_map();
    let cm =
        ContourMap::new(&z_re, &z_im, &f, &mut |_, _, _, _| Ok(())).unwrap();
    let dir = std::env::temp_dir()
        .join(format!("spyres_gyre_contour_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let nm_p = NumPar {
        dump_contour_template: format!(
            "{}/map.%I.%i.h5",
            dir.to_string_lossy()
        ),
        ..NumPar::default()
    };
    cm.dump(&nm_p, 42).expect("dump");
    let file = dir.join("map.00042.42.h5");
    let bytes = std::fs::read(&file).expect("dump file");
    assert_eq!(&bytes[..8], b"\x89HDF\r\n\x1a\n");
    std::fs::remove_file(&file).unwrap();
    std::fs::remove_dir(&dir).unwrap();
}

#[test]
fn closed_contour_loop_merges_via_delete_paths() {
    // 3 x 3 grid with negative centre (1, 1) and positive border: four
    // segments form one closed contour whose last cell enters the
    // i_cp_a != 0 && i_cp_b != 0 branch and calls delete_paths.
    let z = vec![0.0, 1.0, 2.0];
    let mut f = Vec::new();
    for &y in &z {
        for &x in &z {
            let r2 = (x - 1.0) * (x - 1.0) + (y - 1.0) * (y - 1.0);
            f.push(ExtC::from_cplx(c(r2 - 0.5, 1.0)));
        }
    }
    let cm = ContourMap::new(&z, &z, &f, &mut |_, _, _, _| Ok(())).unwrap();
    assert_eq!(cm.cp_re.len(), 1);
    // Upstream merges cp(i_cp_a) and cp(i_cp_b) even when both index the same
    // 4-point path (contour_map_m.fypp:376-387), producing 8 points before
    // calling delete_paths on [1, 1].
    assert_eq!(cm.cp_re[0].n(), 8);
    assert_eq!(cm.cp_im.len(), 0);
}
