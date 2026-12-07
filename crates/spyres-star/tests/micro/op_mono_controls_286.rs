// SPDX-License-Identifier: GPL-3.0-or-later
//! Issue `#286` OP monochromatic opacity `&controls`: parsing, upstream
//! defaults (`star/defaults/controls.defaults:7666-7817`), and dispatch-time
//! error deferral for an unknown `op_mono_method` (`#1199`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use spyres_star::controls::op_mono::OpMonoControls;
use spyres_star::inlist::inventory::supported_star_control_inventory;
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::micro::op_mono::check_get_kap_op_mono;
use spyres_star::StarError;

struct TempCaseGuard {
    root: PathBuf,
}

impl TempCaseGuard {
    fn new(tag: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "spyres_star_286_op_mono_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp case dir");
        Self { root }
    }

    fn load(&self, contents: &str) -> Result<InlistBundle, StarError> {
        let path = self.root.join("inlist");
        fs::write(&path, contents).expect("write inlist");
        InlistBundle::from_file(&path)
    }
}

impl Drop for TempCaseGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

const OP_MONO_KEYS: [&str; 10] = [
    "op_mono_data_path",
    "op_mono_data_cache_filename",
    "op_mono_method",
    "emesh_data_for_op_mono_path",
    "high_logt_op_mono_full_off",
    "high_logt_op_mono_full_on",
    "low_logt_op_mono_full_off",
    "low_logt_op_mono_full_on",
    "op_mono_min_x_to_include",
    "use_op_mono_alt_get_kap",
];

#[test]
fn every_op_mono_control_is_supported_and_upstream() {
    let inv = supported_star_control_inventory();
    let upstream = spyres_schema::upstream_section_keys("controls")
        .expect("controls schema");
    for key in OP_MONO_KEYS {
        assert!(inv.controls_supported.contains(key), "{key} not supported");
        assert!(upstream.contains(key), "{key} not an upstream control");
    }
}

#[test]
fn absent_controls_keep_upstream_defaults() {
    let g = TempCaseGuard::new("defaults");
    let b = g.load("&controls\n/\n").expect("load inlist");
    assert_eq!(b.controls.op_mono, OpMonoControls::default());
    assert_eq!(b.controls.op_mono.op_mono_method, "hu");
}

#[test]
fn inlist_values_populate_every_op_mono_control() {
    let g = TempCaseGuard::new("values");
    let b = g
        .load(
            "&controls\n\
               op_mono_data_path = '/data/OP4STARS_1.3/mono'\n\
               op_mono_data_cache_filename = '/cache/op_mono_cache.bin'\n\
               op_mono_method = 'mombarg'\n\
               emesh_data_for_op_mono_path = '/data/grid.txt'\n\
               high_logT_op_mono_full_off = 6.3d0\n\
               high_logT_op_mono_full_on = 5.8d0\n\
               low_logT_op_mono_full_off = 3.5d0\n\
               low_logT_op_mono_full_on = 4d0\n\
               op_mono_min_X_to_include = 1d-10\n\
               use_op_mono_alt_get_kap = .true.\n\
             /\n",
        )
        .expect("load inlist");
    let o = &b.controls.op_mono;
    assert_eq!(o.op_mono_data_path, "/data/OP4STARS_1.3/mono");
    assert_eq!(o.op_mono_data_cache_filename, "/cache/op_mono_cache.bin");
    assert_eq!(o.op_mono_method, "mombarg");
    assert_eq!(o.emesh_data_for_op_mono_path, "/data/grid.txt");
    assert_eq!(o.high_logt_op_mono_full_off, 6.3);
    assert_eq!(o.high_logt_op_mono_full_on, 5.8);
    assert_eq!(o.low_logt_op_mono_full_off, 3.5);
    assert_eq!(o.low_logt_op_mono_full_on, 4.0);
    assert_eq!(o.op_mono_min_x_to_include, 1.0e-10);
    assert!(o.use_op_mono_alt_get_kap);
}

#[test]
fn unknown_op_mono_method_defers_error_to_dispatch() {
    let g = TempCaseGuard::new("bad_method");
    let inactive = g
        .load("&controls\n  op_mono_method = 'seaton  '\n/\n")
        .expect(
            "unknown op_mono_method must be accepted at inlist load (#1199)",
        );
    assert_eq!(inactive.controls.op_mono.op_mono_method, "seaton");
    check_get_kap_op_mono(&inactive.controls.op_mono, 5, 5.0)
        .expect("inactive OP mono must not dispatch on op_mono_method");

    let active = g
        .load(
            "&controls\n  op_mono_method = 'seaton'\n  \
             high_logT_op_mono_full_off = 6.3d0\n  \
             high_logT_op_mono_full_on = 5.8d0\n/\n",
        )
        .expect("inlist with active OP mono bounds and unknown method loads");
    let err = check_get_kap_op_mono(&active.controls.op_mono, 5, 5.0)
        .expect_err("active OP mono dispatch must fail on unknown method");
    assert!(matches!(err, StarError::InvalidInput(_)), "{err:?}");
    let msg = err.to_string();
    assert!(
        msg.contains("Invalid argument for op_mono_method."),
        "{msg}"
    );
    assert!(msg.contains("'seaton'"), "{msg}");
    assert!(msg.contains("'hu', 'mombarg'"), "{msg}");
}

#[test]
fn wrong_type_for_an_op_mono_control_is_an_explicit_error() {
    let g = TempCaseGuard::new("bad_type");
    let err = g
        .load("&controls\n  high_logT_op_mono_full_off = 'hot'\n/\n")
        .expect_err("string for a real control must fail");
    assert!(matches!(err, StarError::InvalidInput(_)), "{err:?}");
}
