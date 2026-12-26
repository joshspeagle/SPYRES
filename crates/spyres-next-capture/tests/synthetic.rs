// SPDX-License-Identifier: GPL-3.0-or-later
//! Loader tests on synthetic captures (`#2219`).
//!
//! The committed snapshot `tests/fixtures/lab_capture/synthetic/` was
//! written by the Python capture library from a dump in the frozen record
//! layout whose values follow closed formulas of (model, zone, slot); the
//! formulas below are the ones in `tests/fixtures/lab_capture/synthetic.py`.
//! Every check is exact.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use spyres_next_capture::mapping::{
    attach_mlt_vc, block_tridiagonal, frozen_x_scale, hot_zones, mlt_vc_field,
    require_j_rot, residual, state_from_zones, state_with_mlt_vc_from_zones,
    try_frozen_x_scale, zone_inputs, VarMap, MLT_VC_AUX_COLUMN, MLT_VC_FIELD,
    MLT_VC_OWNER,
};
use spyres_next_capture::stepdump::{StepDump, ZoneRecords, AUX_COLUMNS};
use spyres_next_capture::{Capture, CaptureError};
use spyres_next_engine::state::{RemapPolicy, StructVar, VarClass};

const NZ: usize = 3;
const NVH: usize = 5;
const NVAR: usize = 7;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/lab_capture/synthetic")
}

#[allow(clippy::cast_precision_loss)]
fn state_value(model: u64, zone: usize, col: usize) -> f64 {
    if col < NVH {
        100.0 * col as f64 + zone as f64 + model as f64 / 1024.0
    } else {
        0.5 + zone as f64 / 64.0 + (col - NVH) as f64 / 128.0
    }
}

#[allow(clippy::cast_precision_loss)]
fn equ_value(model: u64, zone: usize, i: usize) -> f64 {
    -(zone as f64 + i as f64 / 16.0) - model as f64 / 4096.0
}

#[allow(clippy::cast_precision_loss)]
fn jac_value(block: usize, it: usize, zone: usize, i: usize, j: usize) -> f64 {
    block as f64 * 10000.0
        + it as f64 * 1000.0
        + zone as f64 * 100.0
        + i as f64 * 10.0
        + j as f64
}

fn pad4(n: usize) -> usize {
    n.next_multiple_of(4)
}

#[test]
fn committed_fixture_verifies_and_lists_every_call() {
    let cap = Capture::open(&fixture()).unwrap();
    let m = &cap.manifest;
    assert_eq!(
        (m.suite.as_str(), m.case.as_str(), m.part),
        ("star", "synthetic_case", 1)
    );
    assert_eq!(
        (m.engine.as_str(), m.engine_version.as_str()),
        ("mesa-26.4.1", "0.2.0")
    );
    assert_eq!(m.files.len(), 2);
    let keys: Vec<_> = m
        .snapshots
        .iter()
        .map(|s| (s.model, s.call, s.nz))
        .collect();
    assert_eq!(keys, [(7, 1, 3), (8, 1, 3), (8, 2, 0)]);
    assert_eq!(m.species_names, ["h1", "he4"]);
    assert!(m.snapshots[0].has("jacobian"));
    assert_eq!(m.snapshots[0].jacobian_iterations, [1, 2]);
}

#[test]
fn state_loads_with_exact_values_in_surface_first_order() {
    let cap = Capture::open(&fixture()).unwrap();
    let snap = cap.snapshot(1, 7, 1).unwrap();
    let s = snap.state().unwrap();
    assert_eq!(s.n_zones(), NZ);
    let vel = s.vel.as_ref().unwrap();
    for k in 0..NZ {
        let z = k + 1;
        assert_eq!(s.ln_rho[k].to_bits(), state_value(7, z, 0).to_bits());
        assert_eq!(s.ln_t[k].to_bits(), state_value(7, z, 1).to_bits());
        assert_eq!(s.ln_r[k].to_bits(), state_value(7, z, 2).to_bits());
        assert_eq!(s.lum[k].to_bits(), state_value(7, z, 3).to_bits());
        assert_eq!(vel[k].to_bits(), state_value(7, z, 4).to_bits());
        assert_eq!(s.x.get(0, k), state_value(7, z, 5));
        assert_eq!(s.x.get(1, k), state_value(7, z, 6));
        #[allow(clippy::cast_precision_loss)]
        let dm = f64::from_bits((1023 + 100) << 52) * z as f64;
        assert_eq!(s.dm[k], dm);
    }
    // Species-major storage: species 0 over all zones, then species 1.
    assert_eq!(
        s.x.species(1),
        [s.x.get(1, 0), s.x.get(1, 1), s.x.get(1, 2)]
    );
    assert!(s.j_rot.is_none());
    assert_eq!(s.dt, 7000.0);
    assert_eq!(s.model_number, 6);
    assert_eq!(s.age, 1000.5 * 6.0 * 31_557_600.0);
}

#[test]
fn layout_is_canonical_and_jacobian_maps_blocks_exactly() {
    let cap = Capture::open(&fixture()).unwrap();
    let snap = cap.snapshot(1, 7, 1).unwrap();
    let layout = snap.layout(pad4).unwrap();
    assert_eq!(
        layout.classes(),
        [
            VarClass::Structure(StructVar::LnRho),
            VarClass::Structure(StructVar::LnT),
            VarClass::Structure(StructVar::LnR),
            VarClass::Structure(StructVar::Lum),
            VarClass::Structure(StructVar::Vel),
            VarClass::Composition(0),
            VarClass::Composition(1),
        ]
    );
    assert_eq!(layout.block_size(), 8);
    for it in [1, 2] {
        let m = snap.jacobian(&layout, it).unwrap();
        assert_eq!((m.n_zones(), m.n_vars()), (NZ, 8));
        for k in 0..NZ {
            for r in 0..8 {
                for c in 0..8 {
                    let idx = m.index(k, r, c);
                    let (d, l, u) = if r < NVAR && c < NVAR {
                        let z = k + 1;
                        let at = |b| jac_value(b, it, z, r + 1, c + 1);
                        (
                            at(2),
                            if k > 0 { at(1) } else { 0.0 },
                            if k + 1 < NZ { at(3) } else { 0.0 },
                        )
                    } else {
                        (if r == c { 1.0 } else { 0.0 }, 0.0, 0.0)
                    };
                    assert_eq!(m.diag[idx], d, "diag k={k} r={r} c={c}");
                    assert_eq!(m.lower[idx], l, "lower k={k} r={r} c={c}");
                    assert_eq!(m.upper[idx], u, "upper k={k} r={r} c={c}");
                }
            }
        }
    }
    // Column-major blocks: element (row 0, column 1) of zone 0 sits at 8.
    let m = snap.jacobian(&layout, 1).unwrap();
    assert_eq!(m.diag[8], jac_value(2, 1, 1, 1, 2));
    assert_eq!(m.diag[1], jac_value(2, 1, 1, 2, 1));
}

#[test]
fn residual_and_aux_follow_the_layout() {
    let cap = Capture::open(&fixture()).unwrap();
    let snap = cap.snapshot(1, 8, 1).unwrap();
    let layout = snap.layout(pad4).unwrap();
    let f = snap.residual(&layout).unwrap();
    assert_eq!(f.len(), NZ * 8);
    for k in 0..NZ {
        for r in 0..8 {
            let want = if r < NVAR {
                equ_value(8, k + 1, r)
            } else {
                0.0
            };
            assert_eq!(f[k * 8 + r], want);
        }
    }
    let aux = snap.aux().unwrap();
    assert_eq!(aux.p_eos, [1010.0, 1020.0, 1030.0]);
    assert_eq!(aux.cp, [1019.0, 1029.0, 1039.0]);
    assert_eq!(aux.eps_nuc, [1015.0, 1025.0, 1035.0]);
}

#[test]
fn retry_call_without_zone_records_is_reported_missing() {
    let cap = Capture::open(&fixture()).unwrap();
    let snap = cap.snapshot(1, 8, 2).unwrap();
    assert_eq!(snap.call.dt, 4000.0);
    assert_eq!(snap.call.iterations.len(), 2);
    assert!(matches!(snap.state(), Err(CaptureError::Missing(_))));
    let layout = snap.layout(pad4).unwrap();
    assert!(matches!(
        snap.jacobian(&layout, 1),
        Err(CaptureError::Missing(_))
    ));
    assert!(matches!(
        cap.snapshot(1, 9, 1),
        Err(CaptureError::Missing(_))
    ));
}

#[test]
fn solver_scalars_are_kept_per_iteration() {
    let cap = Capture::open(&fixture()).unwrap();
    let call = cap.snapshot(1, 7, 1).unwrap().call;
    assert_eq!(call.residual_norm, 0.5);
    let it = call.iteration(2).unwrap();
    assert_eq!(it.corr, Some([1e-3, -2e-3]));
    assert_eq!(it.newton, Some([1.0, 1.0, -1.0]));
    assert_eq!(it.fold, Some(0.25));
    assert_eq!(it.tries, [(1, [1.0, 1.0, 0.1, 0.2])]);
    assert_eq!(it.resid, Some([1.0, 0.5, 0.75]));
}

#[test]
fn changed_file_fails_hash_verification() {
    let dir = std::env::temp_dir()
        .join(format!("spyres-capture-test-{}", std::process::id()));
    let src = fixture();
    let files = ["manifest.toml", "stepdump.txt", "trace/LOGS/history.data"];
    std::fs::create_dir_all(dir.join("trace/LOGS")).unwrap();
    for rel in files {
        std::fs::copy(src.join(rel), dir.join(rel)).unwrap();
    }
    assert!(Capture::open(&dir).is_ok());
    let mut text = std::fs::read_to_string(dir.join("stepdump.txt")).unwrap();
    text.push_str("DONE\n");
    std::fs::write(dir.join("stepdump.txt"), text).unwrap();
    let res = Capture::open(&dir);
    for rel in files {
        std::fs::remove_file(dir.join(rel)).unwrap();
    }
    std::fs::remove_dir(dir.join("trace/LOGS")).unwrap();
    std::fs::remove_dir(dir.join("trace")).unwrap();
    std::fs::remove_dir(&dir).unwrap();
    assert!(matches!(res, Err(CaptureError::HashMismatch { .. })));
}

/// A two-zone dump of model 3 with frozen variable names `names`
/// (five structure slots and one species); `STATE` holds `10 z + c`,
/// `EQU` holds `-(10 z + i)` and the diagonal Jacobian block
/// `100 z + 10 i + j` (lower: its negative, upper: plus one half).
fn permuted_dump(names: &str) -> String {
    let h = |x: f64| format!("{:016X}", x.to_bits());
    let join = |v: Vec<f64>| v.into_iter().map(h).collect::<Vec<_>>().join(" ");
    let mut s = String::from("RUN\n");
    let _ = writeln!(s, "NAMES 1 6 5 1 2 {names}");
    let _ = writeln!(s, "EQNAMES 1 6 e0 e1 e2 e3 e4 e5");
    let _ = writeln!(s, "CALL 1 3 {} -1 -1", join(vec![10.0, 0.0, 0.0]));
    for z in 1..=2 {
        let state = (0..6).map(|c| f64::from(10 * z + c)).collect();
        let _ = writeln!(s, "STATE 1 3 {z} {}", join(state));
        let _ = writeln!(s, "DM 1 3 {z} {}", h(1.0));
        let _ = writeln!(s, "AUX 1 3 {z} {}", join(vec![0.0; 10]));
        let equ = (0..6).map(|i| f64::from(-(10 * z + i))).collect();
        let _ = writeln!(s, "EQU 1 3 {z} {}", join(equ));
    }
    for z in 1..=2_i32 {
        for j in 1..=6_i32 {
            for i in 1..=6_i32 {
                let v = f64::from(100 * z + 10 * i + j);
                let mut rec = |tag: &str, x: f64| {
                    let _ =
                        writeln!(s, "XTRA {tag} 3 1 {i} {j} {z} {} x", h(x));
                };
                if z > 1 {
                    rec("JAC_L", -v);
                }
                rec("JAC_D", v);
                if z < 2 {
                    rec("JAC_U", v + 0.5);
                }
            }
        }
    }
    s
}

#[test]
fn mapping_follows_names_not_positions() {
    // Frozen slots: 0 lnT, 1 lnd, 2 L, 3 lnR, 4 v, 5 one species.
    let dump =
        StepDump::parse_str(&permuted_dump("lnT lnd L lnR v x1")).unwrap();
    let names = &dump.names[&1];
    let call = dump.call(1, 3, 1).unwrap();
    let zones = call.zones.as_ref().unwrap();
    let map = VarMap::from_names(names).unwrap();
    let layout = map.layout(|n| n).unwrap();
    // New order lnRho, lnT, lnR, Lum, Vel, X0 reads frozen 1, 0, 3, 2, 4, 5.
    assert_eq!(map.permutation(&layout).unwrap(), [1, 0, 3, 2, 4, 5]);
    assert_eq!(map.slots[1].equation.as_deref(), Some("e1"));
    let st = state_from_zones(names, zones, call.dt, 0.0, 2).unwrap();
    assert_eq!(st.ln_rho, [11.0, 21.0]);
    assert_eq!(st.ln_t, [10.0, 20.0]);
    assert_eq!(st.ln_r, [13.0, 23.0]);
    assert_eq!(st.lum, [12.0, 22.0]);
    assert_eq!(st.vel.as_deref(), Some([14.0, 24.0].as_slice()));
    assert_eq!(st.j_rot, None);
    assert_eq!(st.x.get(0, 0), 15.0);
    assert_eq!(st.x.get(0, 1), 25.0);
    // Frozen slot of each new position, as u32 for exact value formulas.
    let perm: [u32; 6] = [1, 0, 3, 2, 4, 5];
    let f = residual(&map, &layout, zones).unwrap();
    for (k, z) in [(0_usize, 1_u32), (1, 2)] {
        for (r, &fr) in perm.iter().enumerate() {
            assert_eq!(f[k * 6 + r], -f64::from(10 * z + fr));
        }
    }
    let jac = call.iteration(1).unwrap().jacobian.as_ref().unwrap();
    let m = block_tridiagonal(&map, &layout, jac, 2).unwrap();
    for (k, z) in [(0_usize, 1_u32), (1, 2)] {
        for (r, &fr) in perm.iter().enumerate() {
            for (c, &fc) in perm.iter().enumerate() {
                let v = f64::from(100 * z + 10 * (fr + 1) + fc + 1);
                let idx = m.index(k, r, c);
                assert_eq!(m.diag[idx], v);
                assert_eq!(m.lower[idx], if k == 1 { -v } else { 0.0 });
                assert_eq!(m.upper[idx], if k == 0 { v + 0.5 } else { 0.0 });
            }
        }
    }
}

#[test]
fn unsupported_variables_and_malformed_records_are_errors() {
    let dump =
        StepDump::parse_str(&permuted_dump("lnd lnT lnR L u x1")).unwrap();
    assert!(matches!(
        VarMap::from_names(&dump.names[&1]),
        Err(CaptureError::UnsupportedVariable(v)) if v == "u"
    ));
    let text = permuted_dump("lnd lnT lnR L v x1");
    let swapped = text.replacen("STATE 1 3 1 ", "STATE 1 3 2 ", 1);
    assert!(matches!(
        StepDump::parse_str(&swapped),
        Err(CaptureError::Parse { .. })
    ));
    let early = "RUN\nNAMES 1 1 1 0 1 lnd\nDM 1 3 1 3FF0000000000000\n";
    assert!(matches!(
        StepDump::parse_str(early),
        Err(CaptureError::Parse { line: 3, .. })
    ));
    let short = text.replacen("CALL 1 3 ", "CALL 1 3 0 ", 1);
    assert!(StepDump::parse_str(&short).is_err());
}

#[test]
fn x_scale_hot_zones_and_zone_inputs() {
    let dump =
        StepDump::parse_str(&permuted_dump("lnd lnT lnR L v x1")).unwrap();
    let names = &dump.names[&1];
    let call = dump.call(1, 3, 1).unwrap();
    let zones = call.zones.as_ref().unwrap();
    let map = VarMap::from_names(names).unwrap();
    // STATE values are 10 z + c >= 10, so every structure scale is |x| and
    // the species scale is max(xa, xa_scale) with xa = 10 z + 5.
    let xs = frozen_x_scale(&map, zones, 1e-5);
    assert_eq!(
        xs,
        [
            10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 20.0, 21.0, 22.0, 23.0, 24.0,
            25.0
        ]
    );
    let st = state_from_zones(names, zones, call.dt, 0.0, 2).unwrap();
    assert_eq!(hot_zones(&st, 15.0), [1]);
    let inp = zone_inputs(&st, vec![1]).unwrap();
    assert_eq!(inp.ln_rho, [20.0]);
    assert_eq!(inp.ln_t, [21.0]);
    assert_eq!(inp.x.get(0, 0), 25.0);
    assert_eq!(inp.dt, 10.0);
    assert!(zone_inputs(&st, vec![2]).is_err());
}

#[test]
fn j_rot_maps_real_frozen_records_and_fails_loudly_when_absent() {
    let dump =
        StepDump::parse_str(&permuted_dump("lnd lnT lnR L j_rot x1")).unwrap();
    let names = &dump.names[&1];
    let call = dump.call(1, 3, 1).unwrap();
    let zones = call.zones.as_ref().unwrap();
    let map = VarMap::from_names(names).unwrap();
    assert_eq!(map.slots[4].class, VarClass::AngularMomentum);
    let layout = map.layout(|n| n).unwrap();
    assert_eq!(
        layout.classes(),
        [
            VarClass::Structure(StructVar::LnRho),
            VarClass::Structure(StructVar::LnT),
            VarClass::Structure(StructVar::LnR),
            VarClass::Structure(StructVar::Lum),
            VarClass::AngularMomentum,
            VarClass::Composition(0),
        ]
    );
    let st = state_from_zones(names, zones, call.dt, 0.0, 2).unwrap();
    assert_eq!(st.vel, None);
    assert_eq!(st.j_rot.as_deref(), Some([14.0, 24.0].as_slice()));
    assert_eq!(require_j_rot(&st).unwrap(), [14.0, 24.0]);

    // Exact frozen j_rot scale requires cgrav, m, and r_start (absent from
    // stepdump), so try_frozen_x_scale must fail rather than approximate it.
    assert!(matches!(
        try_frozen_x_scale(&map, zones, 1e-5),
        Err(CaptureError::Missing(_))
    ));

    // Residual and Jacobian blocks round-trip with j_rot in canonical order.
    let f = residual(&map, &layout, zones).unwrap();
    assert_eq!(f[4], -14.0);
    assert_eq!(f[10], -24.0);
    let jac = call.iteration(1).unwrap().jacobian.as_ref().unwrap();
    let m = block_tridiagonal(&map, &layout, jac, 2).unwrap();
    assert_eq!(m.diag[m.index(0, 4, 4)], 155.0);
    assert_eq!(m.diag[m.index(1, 4, 4)], 255.0);

    // Duplicate j_rot is a shape error.
    let dup =
        StepDump::parse_str(&permuted_dump("lnd lnT lnR j_rot j_rot x1"))
            .unwrap();
    assert!(matches!(
        VarMap::from_names(&dup.names[&1]),
        Err(CaptureError::Shape(_))
    ));
    assert!(matches!(
        state_from_zones(&dup.names[&1], dup.call(1, 3, 1).unwrap().zones.as_ref().unwrap(), 10.0, 0.0, 2),
        Err(CaptureError::Shape(_))
    ));

    // w_div_wc has no counterpart in State and stays unsupported.
    let wc =
        StepDump::parse_str(&permuted_dump("lnd lnT lnR L w_div_wc x1"))
            .unwrap();
    assert!(matches!(
        VarMap::from_names(&wc.names[&1]),
        Err(CaptureError::UnsupportedVariable(v)) if v == "w_div_wc"
    ));

    // Synthetic fixture has no j_rot record: state_with_rotation fails loudly.
    let cap = Capture::open(&fixture()).unwrap();
    let snap = cap.snapshot(1, 7, 1).unwrap();
    assert!(matches!(
        snap.state_with_rotation(),
        Err(CaptureError::Missing(_))
    ));
    assert!(matches!(
        require_j_rot(&snap.state().unwrap()),
        Err(CaptureError::Missing(_))
    ));

    // Without j_rot, try_frozen_x_scale matches frozen_x_scale.
    let no_rot =
        StepDump::parse_str(&permuted_dump("lnd lnT lnR L v x1")).unwrap();
    let nr_map = VarMap::from_names(&no_rot.names[&1]).unwrap();
    let nr_zones = no_rot.call(1, 3, 1).unwrap().zones.as_ref().unwrap();
    assert_eq!(
        try_frozen_x_scale(&nr_map, nr_zones, 1e-5).unwrap(),
        frozen_x_scale(&nr_map, nr_zones, 1e-5)
    );
}

#[test]
fn mlt_vc_loads_from_aux_column_6_and_validates_errors() {
    assert_eq!(AUX_COLUMNS[MLT_VC_AUX_COLUMN], "mlt_vc");

    let cap = Capture::open(&fixture()).unwrap();
    let snap = cap.snapshot(1, 8, 1).unwrap();
    let aux = snap.aux().unwrap();
    let field = snap.mlt_vc_field().unwrap();
    assert_eq!(field.name, MLT_VC_FIELD);
    assert_eq!(field.owner, MLT_VC_OWNER);
    assert_eq!(field.policy, RemapPolicy::Lagged);
    assert_eq!(field.values, aux.mlt_vc);
    assert_eq!(field.values, [1016.0, 1026.0, 1036.0]);

    let st = snap.state_with_mlt_vc().unwrap();
    st.validate().unwrap();
    assert_eq!(st.field(MLT_VC_FIELD).unwrap().values, aux.mlt_vc);

    let mut st2 =
        state_with_mlt_vc_from_zones(snap.names, snap.call.zones.as_ref().unwrap(), snap.call.dt, st.age, st.model_number)
            .unwrap();
    assert_eq!(st2, st);

    // Attaching mlt_vc twice fails and leaves state.fields unchanged.
    let err = attach_mlt_vc(&mut st2, snap.call.zones.as_ref().unwrap());
    assert!(matches!(err, Err(CaptureError::Config(_))));
    assert_eq!(st2.fields.len(), 1);

    // Malformed AUX records fail loudly.
    let empty = ZoneRecords::default();
    assert!(matches!(mlt_vc_field(&empty), Err(CaptureError::Shape(_))));
    let short = ZoneRecords {
        nz: 2,
        aux: vec![0.0; 10],
        ..ZoneRecords::default()
    };
    assert!(matches!(mlt_vc_field(&short), Err(CaptureError::Shape(_))));
    assert!(matches!(
        attach_mlt_vc(&mut st2, &short),
        Err(CaptureError::Shape(_))
    ));
}

fn hex_vals(count: usize, val: f64) -> String {
    (0..count)
        .map(|_| format!("{:016X}", val.to_bits()))
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn hydro_only_relax_equ_parses_and_rejects_bad_or_mixed_widths() {
    let nvh = 5usize;
    let sp = 22usize;
    let nvar = nvh + sp;
    let var_names = (0..nvar)
        .map(|i| format!("v{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let eq_names = (0..nvar)
        .map(|i| format!("e{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let dt = format!("{:016X}", 1.0_f64.to_bits());
    let z0 = format!("{:016X}", 0.0_f64.to_bits());
    let build = |m1_equ: usize, m2_equ: usize, m2_z2_equ: usize| {
        format!(
            "RUN\n\
             NAMES 1 {nvar} {nvh} {sp} 2 {var_names}\n\
             EQNAMES 1 {nvar} {eq_names}\n\
             CALL 1 1 {dt} {z0} {z0} 0 0\n\
             STATE 1 1 1 {s}\nDM 1 1 1 {z0}\nAUX 1 1 1 {a}\nEQU 1 1 1 {e1}\n\
             CALL 1 2 {dt} {z0} {z0} 0 0\n\
             STATE 1 2 1 {s}\nDM 1 2 1 {z0}\nAUX 1 2 1 {a}\nEQU 1 2 1 {e2}\n\
             STATE 1 2 2 {s}\nDM 1 2 2 {z0}\nAUX 1 2 2 {a}\nEQU 1 2 2 {e2b}\n\
             DONE\n",
            s = hex_vals(nvar, 1.0),
            a = hex_vals(AUX_COLUMNS.len(), 2.0),
            e1 = hex_vals(m1_equ, 3.0),
            e2 = hex_vals(m2_equ, 4.0),
            e2b = hex_vals(m2_z2_equ, 5.0),
        )
    };

    // Valid: m=1 full 27-col EQU, m=2 hydro-only 5-col EQU on every zone.
    let dump = StepDump::parse_str(&build(nvar, nvh, nvh)).unwrap();
    let z1 = dump.calls[0].zones.as_ref().unwrap();
    assert!(!z1.hydro_only);
    assert_eq!(z1.equ_width, nvar);
    let z2 = dump.calls[1].zones.as_ref().unwrap();
    assert!(z2.hydro_only);
    assert_eq!(z2.equ_width, nvh);
    assert_eq!(z2.equ.len(), 2 * nvh);

    // mapping::residual refuses a hydro-only call cleanly instead of panicking.
    let cap = Capture::open(&fixture()).unwrap();
    let snap = cap.snapshot(1, 8, 1).unwrap();
    let map = VarMap::from_names(snap.names).unwrap();
    let layout = map.layout(|n| n).unwrap();
    let hydro_zones = ZoneRecords {
        nz: NZ,
        equ: vec![0.0; NZ * NVH],
        equ_width: NVH,
        hydro_only: true,
        ..ZoneRecords::default()
    };
    assert!(matches!(
        residual(&map, &layout, &hydro_zones),
        Err(CaptureError::Shape(_))
    ));

    // Invalid widths and mixed widths inside one call are rejected.
    for (m1, m2, m2b) in [
        (nvar, 4, 4),
        (nvar, 6, 6),
        (nvar, 26, 26),
        (nvar, nvh, nvar),
        (nvar, nvar, nvh),
    ] {
        let err = StepDump::parse_str(&build(m1, m2, m2b)).unwrap_err();
        assert!(
            matches!(err, CaptureError::Parse { .. }),
            "expected Parse error for ({m1}, {m2}, {m2b}), got {err:?}"
        );
    }
}

#[test]
fn manifest_validates_state_point_and_step_start_metadata() {
    let cap = Capture::open(&fixture()).unwrap();
    assert!(cap.manifest.step_start.is_none());
    assert!(cap
        .manifest
        .snapshots
        .iter()
        .all(|s| s.state_point.as_deref() == Some("first_solver_call")));

    let raw = std::fs::read_to_string(fixture().join("manifest.toml")).unwrap();
    // Valid [step_start] pointing at a listed file parses cleanly.
    let sha = "0".repeat(64);
    let with_ss = format!(
        "{raw}\n\
         [[files]]\n\
         path = \"step_start/standard.mod\"\n\
         role = \"start_model\"\n\
         facility = \"model\"\n\
         sha256 = \"{sha}\"\n\
         bytes = 12\n\
         \n\
         [step_start]\n\
         state_point = \"step_start\"\n\
         model = 7\n\
         path = \"step_start/standard.mod\"\n\
         source_file = \"standard.mod\"\n"
    );
    let parsed = spyres_next_capture::Manifest::parse(&with_ss).unwrap();
    let ss = parsed.step_start.expect("expected [step_start]");
    assert_eq!(ss.state_point, "step_start");
    assert_eq!(ss.model, 7);
    assert_eq!(ss.path, "step_start/standard.mod");
    assert_eq!(ss.source_file, "standard.mod");

    // Invalid snapshot state_point fails loudly.
    let bad_sp = raw.replacen(
        "state_point = \"first_solver_call\"",
        "state_point = \"bogus\"",
        1,
    );
    assert!(matches!(
        spyres_next_capture::Manifest::parse(&bad_sp),
        Err(CaptureError::Manifest(_))
    ));

    // state_point = "step_end" is accepted.
    let end_sp = raw.replacen(
        "state_point = \"first_solver_call\"",
        "state_point = \"step_end\"",
        1,
    );
    let parsed_end = spyres_next_capture::Manifest::parse(&end_sp).unwrap();
    assert_eq!(
        parsed_end.snapshots[0].state_point.as_deref(),
        Some("step_end")
    );

    // step_start_missing parses when valid and absent on fixture.
    assert!(cap.manifest.step_start_missing.is_none());
    let with_ssm = raw.replacen(
        "schema = \"spyres-capture/1\"",
        "schema = \"spyres-capture/1\"\nstep_start_missing = \"not found\"",
        1,
    );
    let parsed_ssm = spyres_next_capture::Manifest::parse(&with_ssm).unwrap();
    assert!(parsed_ssm.step_start.is_none());
    assert_eq!(parsed_ssm.step_start_missing.as_deref(), Some("not found"));

    // Empty or whitespace step_start_missing is rejected.
    for bad in ["\"\"", "\"   \""] {
        let bad_ssm = raw.replacen(
            "schema = \"spyres-capture/1\"",
            &format!(
                "schema = \"spyres-capture/1\"\nstep_start_missing = {bad}"
            ),
            1,
        );
        assert!(matches!(
            spyres_next_capture::Manifest::parse(&bad_ssm),
            Err(CaptureError::Manifest(_))
        ));
    }

    // Both [step_start] and step_start_missing are rejected.
    let both = with_ss.replacen(
        "schema = \"spyres-capture/1\"",
        "schema = \"spyres-capture/1\"\nstep_start_missing = \"conflict\"",
        1,
    );
    assert!(matches!(
        spyres_next_capture::Manifest::parse(&both),
        Err(CaptureError::Manifest(_))
    ));
}

#[test]
fn manifest_validates_step_end_profile_metadata() {
    let cap = Capture::open(&fixture()).unwrap();
    assert!(cap.manifest.step_end.is_none());

    let raw = std::fs::read_to_string(fixture().join("manifest.toml")).unwrap();
    let sha = "a".repeat(64);
    let note = "lnT, lnR, and lnd come from printed base-10 log columns \
        (logT, logR_cm, logRho) to 17-digit decimal round-off and must not \
        be used for bit-exact binary64 checks.";
    let with_se = format!(
        "{raw}\n\
         [[files]]\n\
         path = \"trace/LOGS/profile1.data\"\n\
         role = \"profile\"\n\
         facility = \"profile\"\n\
         sha256 = \"{sha}\"\n\
         bytes = 42\n\
         \n\
         [step_end]\n\
         state_point = \"step_end\"\n\
         source = \"profile\"\n\
         float_format = \"(1pes40.16e3, 1x)\"\n\
         significant_digits = 17\n\
         history_byte_identical = true\n\
         history_sha256 = \"{sha}\"\n\
         baseline_history_sha256 = \"{sha}\"\n\
         precision_note = \"{note}\"\n\
         files = [\"trace/LOGS/profile1.data\"]\n"
    );
    let parsed = spyres_next_capture::Manifest::parse(&with_se).unwrap();
    let se = parsed.step_end.expect("expected [step_end]");
    assert_eq!(se.state_point, "step_end");
    assert_eq!(se.source, "profile");
    assert_eq!(se.significant_digits, 17);
    assert!(se.history_byte_identical);
    assert_eq!(se.history_sha256, se.baseline_history_sha256);
    assert_eq!(se.precision_note, note);
    assert_eq!(se.files, vec!["trace/LOGS/profile1.data"]);

    let bad_sha = "b".repeat(64);
    let base_ok = format!("baseline_history_sha256 = \"{sha}\"");
    let base_bad = format!("baseline_history_sha256 = \"{bad_sha}\"");
    let note_ok = format!("precision_note = \"{note}\"");
    for (old, new) in [
        (
            "history_byte_identical = true",
            "history_byte_identical = false",
        ),
        (base_ok.as_str(), base_bad.as_str()),
        (note_ok.as_str(), "precision_note = \"\""),
        (
            "files = [\"trace/LOGS/profile1.data\"]",
            "files = [\"trace/LOGS/missing.data\"]",
        ),
    ] {
        let bad = with_se.replacen(old, new, 1);
        assert!(
            matches!(
                spyres_next_capture::Manifest::parse(&bad),
                Err(CaptureError::Manifest(_))
            ),
            "expected Manifest error replacing {old:?} -> {new:?}"
        );
    }
}
