// SPDX-License-Identifier: GPL-3.0-or-later
//! The tiled `HELM` store against the frozen full table (#2225): every
//! vertex of corner, edge and interior tiles, and `compute_ideal_ele`
//! over the grid and past its edges, bit for bit.

use spyres_autodiff::AutoDiffReal2VarOrder3 as D3;
use spyres_eos::helm::{HELM_IMAX, HELM_JMAX};
use spyres_eos::HelmTable;
use spyres_next_eos::helm_store::{default_path, HelmStore, IdealEle, TI, TJ};

fn bits(v: &D3) -> [u64; 10] {
    [
        v.val,
        v.d1val1,
        v.d1val2,
        v.d2val1,
        v.d1val1_d1val2,
        v.d2val2,
        v.d3val1,
        v.d2val1_d1val2,
        v.d1val1_d2val2,
        v.d3val2,
    ]
    .map(f64::to_bits)
}

fn tables() -> (&'static HelmTable, HelmStore) {
    let full = HelmTable::builtin().expect("frozen HELM table");
    let store = HelmStore::open(&default_path()).expect("HELM store");
    (full, store)
}

/// Every vertex of the first, last (partial in both axes), edge and an
/// interior tile has the frozen table's bits.
#[test]
fn tile_vertices_match_frozen_table_bit_for_bit() {
    let (full, store) = tables();
    let dense = full.dense_vertices();
    let (nbi, nbj) = (HELM_IMAX.div_ceil(TI), HELM_JMAX.div_ceil(TJ));
    let mut seen = 0;
    for (bi, bj) in [
        (0, 0),
        (nbi - 1, nbj - 1),
        (nbi - 1, 0),
        (0, nbj - 1),
        (20, 30),
    ] {
        for j in bj * TJ..((bj + 1) * TJ).min(HELM_JMAX) {
            for i in bi * TI..((bi + 1) * TI).min(HELM_IMAX) {
                let a = &dense[j * HELM_IMAX + i];
                let b = store.vertex(i, j).expect("vertex");
                let flat = |v: &spyres_eos::HelmVertex| {
                    v.f.iter()
                        .chain(&v.dpdf)
                        .chain(&v.ef)
                        .chain(&v.xf)
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>()
                };
                assert_eq!(flat(a), flat(b), "vertex ({i}, {j})");
                seen += 1;
            }
        }
    }
    // Full tiles 64 x 16; the last tile along each axis has 13 density
    // and 9 temperature points (2701 = 42 * 64 + 13, 1001 = 62 * 16 + 9).
    assert_eq!(seen, 2 * 64 * 16 + 13 * 9 + 13 * 16 + 64 * 9);
    assert_eq!(store.tiles_read(), 5);
}

/// `compute_ideal_ele` from tiles equals the frozen one on every output
/// and derivative, across the grid, at nodes and between them, and past
/// both ends of each axis (where the cell index clamps).
#[test]
fn ideal_ele_matches_frozen_table_bit_for_bit() {
    let (full, store) = tables();
    let mut n = 0;
    for k in 0..=230 {
        let log_t = 2.9 + 0.0453 * f64::from(k);
        let temp = spyres_math::exp10(log_t);
        for m in 0..=290 {
            let log_din = -12.3 + 0.0953 * f64::from(m);
            let din = spyres_math::exp10(log_din);
            for ye in [0.5, 0.0412, 0.87] {
                let a = full.ideal_ele(temp, din, log_t, ye).expect("frozen");
                let b = store.ideal_ele(temp, din, log_t, ye).expect("store");
                assert_eq!(
                    [bits(&a.0), bits(&a.1), bits(&a.2)],
                    [bits(&b.0), bits(&b.1), bits(&b.2)],
                    "log T {log_t}, log din {log_din}, ye {ye}"
                );
                n += 1;
            }
        }
    }
    assert_eq!(n, 231 * 291 * 3);
}
