// SPDX-License-Identifier: GPL-3.0-or-later
//! A case whose network file is in its own folder (`carbon_kh`'s
//! `minimal.net`, four species and no reactions) is read with that
//! network everywhere the intake and the run name species, as MESA reads
//! `<work dir>/<net file>` first (`net/private/net_initialize.f90:286-302`).

use std::path::PathBuf;

use spyres_next_lab::intake::CaseConfig;
use spyres_next_star::species::{Species, StarNetwork};

fn inputs() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

#[test]
fn a_case_with_its_own_network_file_reads_it_at_intake_and_in_the_run() {
    let h = inputs().join("star/test_suite/carbon_kh/inlist_carbon_kh_header");
    let c = CaseConfig::read(&h, &inputs()).unwrap();
    assert_eq!(c.config.net_name, "minimal.net");
    for l in &c.report.lines {
        let s = format!("{:?}", l.class);
        assert!(!s.contains("unknown net file"), "{}: {s}", l.name);
    }
    let dir = c.config.special_rates.dir.as_deref();
    assert!(dir.is_some());
    let sp = Species::of_net_in_dir("minimal.net", dir).unwrap();
    assert_eq!(sp.names(), ["h1", "he4", "c12", "o16"]);
    assert!(Species::of_net_name("minimal.net").is_err());
    let net = StarNetwork::for_config(&c.config).unwrap();
    assert_eq!(net.network().n_species(), 4);
}

#[test]
fn the_fake_fe56_capture_settings_reach_the_runs_network_at_mesas_default() {
    let h = inputs().join(
        "star/test_suite/20M_pre_ms_to_core_collapse/inlist_to_lgTmax_header",
    );
    let c = CaseConfig::read(&h, &inputs()).unwrap();
    assert_eq!(c.config.fe56ec, (1e-7, 3e9));
    assert!(!c.report.refused_keys().contains("fe56ec_fake_factor"));
    assert!(!c
        .report
        .refused_keys()
        .contains("min_t_for_fe56ec_fake_factor"));
}
