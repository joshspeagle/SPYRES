// SPDX-License-Identifier: GPL-3.0-or-later
//! `make_env`'s envelope built by its hook (`#2225`): the model the run
//! starts from is the model its file holds.

use spyres_extras_next::{CaseValues, MakeEnv};
use spyres_next_lab::intake::levels::{Policy, FINDING_REPLACEMENT_LAYERED};
use spyres_next_lab::intake::{CaseConfig, Report};
use spyres_next_star::hooks::StarHooks;
use spyres_next_star::init_mod::{load_mod_str, StartOverrides};
use spyres_next_star::species::Species;
use spyres_next_star::write_mod::{format_mod, ModMeta};

struct FromReport<'a>(&'a Report);

impl CaseValues for FromReport<'_> {
    fn value(&self, name: &str) -> Option<String> {
        self.0
            .lines
            .iter()
            .find(|l| l.group == "controls" && l.name == name)
            .map(|l| l.value.clone())
    }
}

/// The built envelope written with its held envelope mass and read back
/// is the model the run started from, to the bit in every value: MESA's
/// `write_model` writes the held `s% xmstar` and `s% dq(k)`
/// (`star/private/write_model.f90:132, 195`), and the writer, given the
/// held mass, writes it and a `dq` whose product with it is each cell
/// mass. Before, the writer wrote the sum of the cell masses and each mass
/// over that sum, and 203 of the 1500 cell masses read back one unit in
/// the last place off.
#[test]
fn the_built_envelope_read_back_from_its_file_is_the_model_to_the_bit() {
    let inputs = spyres_utils::resolve_mesa_test_inputs_dir();
    let header = inputs.join("star/test_suite/make_env/inlist_env_header");
    let mut read = CaseConfig::read_with(&header, &inputs, true).unwrap();
    let mut env = MakeEnv::from_values(&FromReport(&read.report)).unwrap();
    read.apply_declaration(env.declaration()).unwrap();
    // The inlist replaces two values of the file it is read with: accepted
    // here by name (`#2432`).
    let policy = Policy {
        accept_ids: [FINDING_REPLACEMENT_LAYERED.to_owned()].into(),
        live_dangerously: false,
    };
    let case = read.judge_with_policy(&[], &policy).unwrap();
    let ov = StartOverrides::default();
    let loaded = env.start_model(&case.config, &ov).unwrap().unwrap();
    assert_eq!(loaded.state.n_zones(), 1500);
    let sp = Species::of_net_in_dir(&loaded.header.net_name, None).unwrap();
    let mut meta =
        ModMeta::new(&loaded.header.net_name, loaded.header.initial_z);
    meta.teff = loaded.header.teff;
    meta.xmstar = loaded.header.xmstar;
    let text = format_mod(&loaded.state, &sp, &meta).unwrap();
    let back = load_mod_str(&text, &sp, &ov).unwrap();
    let moved = loaded
        .state
        .dm
        .iter()
        .zip(&back.state.dm)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(moved, 0, "{moved} cell masses moved");
    assert_eq!(back, loaded);
}

/// Built-CLI receipt test (`#2432`): `make_env` builds its starting model
/// via `hooks.start_model()` (not `load_mod_file`), and must still record
/// `star_job.years_for_initial_dt` before evolution step 1 with zero
/// `STAR_ALLOW_MISSING`.
#[test]
fn case_run_make_env_records_years_for_initial_dt_receipt() {
    use std::process::Command;

    const MAKE_ENV_DECL: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../benchmarks/history_harness/replacements/star/make_env.toml"
    );

    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let header = mesa.join("star/test_suite/make_env/inlist_env_header");
    if !header.is_file() {
        eprintln!("skipping: missing {}", header.display());
        return;
    }
    let out = std::env::temp_dir()
        .join(format!("spyres_make_env_rcpt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(&out).expect("mkdir out");

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_case_run"));
    for (k, _) in std::env::vars() {
        if k.starts_with("STAR_") {
            cmd.env_remove(k);
        }
    }
    let res = cmd
        .env("STAR_INLISTS", &header)
        .env("MESA_DIR", &mesa)
        .env("STAR_REPLACEMENTS_FILE", MAKE_ENV_DECL)
        .args(["-", out.to_str().expect("utf8 out"), "control", "1"])
        .output()
        .expect("case_run make_env");
    let stderr = String::from_utf8_lossy(&res.stderr).into_owned();
    let run_txt = std::fs::read_to_string(out.join("run.txt")).ok();
    let _ = std::fs::remove_dir_all(&out);
    assert!(res.status.success(), "make_env failed: {stderr}");
    let run_txt = run_txt.expect("run.txt written");
    assert!(run_txt.contains("receipts:"), "{run_txt}");
    assert!(!run_txt.contains("CFG_RECEIPT_"), "{run_txt}");
}
