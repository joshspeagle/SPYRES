// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `io/phase_tap/mod.rs` (`#[cfg(test)] #[path]`).

use std::io::{self, Write as IoWrite};
use std::sync::{Arc, Mutex};

use super::filter::TapFilter;
use super::tap::TapCore;
use super::*;
use crate::mesh::remap::CellType;
use crate::{StarControls, StarJobControls};

#[derive(Clone, Default)]
struct SharedBuf(Arc<Mutex<Vec<u8>>>);

impl IoWrite for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.lock().expect("buf").extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn make_test_model(nz: usize) -> StarModel {
    let mut m = StarModel::new(
        nz,
        vec![1, 2],
        StarJobControls::default(),
        StarControls::default(),
    );
    m.model_number = 7;
    m.mstar = 2.0e33;
    m.xmstar = 1.99e33;
    m.m_center = 1.0e31;
    m.r_center = 1.0e8;
    m.l_center = 1.0e32;
    m.v_center = 0.0;
    m.dt = 1.0e5;
    m.dt_next = 2.0e5;
    m.time_sec = 3.0e6;
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.tau_factor = 1.0;
    }).unwrap();
    let nz_f = f64::from(u32::try_from(nz).expect("small nz"));
    for k in 0..nz {
        let kf = f64::from(u32::try_from(k).expect("small k"));
        m.dq[k] = 1.0 / nz_f;
        m.dm[k] = m.xmstar * m.dq[k];
        m.r[k] = 1.0e10 + (nz_f - kf) * 1.0e9;
        m.lnd[k] = -10.0 - kf;
        m.ln_t[k] = 14.0 + 0.1 * kf;
        m.ln_r[k] = 23.0 + 0.1 * kf;
        m.lum[k] = 1.0e34;
        m.energy[k] = 1.0e14;
        m.xa[k * 2] = 0.7;
        m.xa[k * 2 + 1] = 0.3;
        m.mlt_vc[k] = 1.0e4;
        m.d_mix[k] = 1.0e8;
    }
    m
}

#[test]
fn hash_matches_fortran_bitwise_formula_and_is_order_sensitive() {
    let a = [1.0_f64, -2.5_f64, 0.0_f64, -0.0_f64];
    let b = [-2.5_f64, 1.0_f64, 0.0_f64, -0.0_f64];
    let h_a = hash_f64_slice(&a);
    let h_b = hash_f64_slice(&b);
    assert_ne!(h_a, h_b);
    assert_eq!(hash_f64_slice(&[-0.0_f64]), 0x8000_0000_0000_0000);
    let h_int = hash_i64_iter([-1_i64, 2_i64, 0_i64, 1_i64]);
    assert_ne!(h_int, hash_i64_iter([2_i64, -1_i64, 0_i64, 1_i64]));
}

#[test]
fn tap_core_emits_relax_remesh_and_amr_records_with_filters() {
    let shared = SharedBuf::default();
    let mut filter = TapFilter {
        stage: Some(2),
        ..TapFilter::default()
    };
    filter.apply_zone_spec("1,mid,nz");
    let mut core = TapCore::new(filter, Box::new(shared.clone()));
    core.write_header();

    let model = make_test_model(4);
    core.begin_stage();
    // Stage 1 is filtered out.
    core.emit_relax_boundary("RELAX_ENTER", "comp", 1, &model);
    core.begin_stage();
    // Stage 2 is emitted.
    core.emit_relax_boundary("RELAX_ENTER", "star_cut", 1, &model);
    core.emit_relax_sub("comp", "before_evolve", 2, &model);
    core.emit_relax_boundary("RELAX_EXIT", "star_cut", 1, &model);

    core.emit_remesh_enter(&model);
    let plan = StandardMeshPlan {
        nz_old: 4,
        dq_old: model.dq.clone(),
        raw_dq_old: model.dq.clone(),
        xq_old: vec![0.0, 0.25, 0.5, 0.75],
        dq_new: model.dq.clone(),
        xq_new: vec![0.0, 0.25, 0.5, 0.75],
        comes_from: vec![0, 1, 2, 3],
        which_gval: vec![1, 1, 2, 3],
        cell_type: vec![
            CellType::Unchanged,
            CellType::Split,
            CellType::Merged,
            CellType::Revised,
        ],
        num_splits: 1,
        num_merges: 1,
        xa_already_cleaned: false,
    };
    core.emit_remesh_plan(&model, &plan);
    core.emit_remesh_sub("post_lnr_lnd", &model, None, false);
    core.emit_remesh_sub("post_lnt", &model, Some(&model.energy), true);
    core.emit_remesh_exit(&model);

    core.emit_amr_enter(&model, 10.0, 0.0);
    core.emit_amr_split(&model, "iter", 1, 2, 3);
    core.emit_amr_merge(&model, "emerg", 1, 1, 5);
    core.emit_amr_exit(&model, 3, 2, 1, 0.0, 0.0);

    let text =
        String::from_utf8(shared.0.lock().expect("buf").clone()).expect("utf8");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[0], "# phase_tap_format: 1");
    assert_eq!(lines[1], "RUN");
    assert_eq!(lines[2], "RUN");
    assert!(lines.iter().any(|l| l.starts_with("RELAX_ENTER 1 ")));
    assert!(lines.iter().any(|l| l.starts_with("RELAX_SUB 1 ")));
    assert!(lines.iter().any(|l| l.starts_with("RELAX_EXIT 1 ")));
    assert!(lines.iter().any(|l| l.starts_with("RELAX_ZONE 1 ")));
    assert!(lines.iter().any(|l| l.starts_with("REMESH_PLAN 1 ")));
    let sub_lnr = lines
        .iter()
        .find(|l| l.contains(" post_lnr_lnd "))
        .expect("post_lnr_lnd");
    let lnr_toks: Vec<&str> = sub_lnr.split_whitespace().collect();
    assert_eq!(lnr_toks[11], "0000000000000000");
    assert_eq!(lnr_toks[14], "0000000000000000");
    let sub_lnt = lines
        .iter()
        .find(|l| l.contains(" post_lnt "))
        .expect("post_lnt");
    let lnt_toks: Vec<&str> = sub_lnt.split_whitespace().collect();
    assert_ne!(lnt_toks[11], "0000000000000000");
    assert!(lines.iter().any(|l| l.starts_with("REMESH_EXIT 1 ")));
    assert!(lines.iter().any(|l| l.starts_with("AMR_SPLIT 1 ")));
    assert!(lines.iter().any(|l| l.starts_with("AMR_MERGE 1 ")));
    assert!(lines.iter().any(|l| l.starts_with("AMR_EXIT 1 ")));
}
