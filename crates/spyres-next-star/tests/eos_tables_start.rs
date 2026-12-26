// SPDX-License-Identifier: GPL-3.0-or-later
//! Every `FreeEOS` table a run reads is opened and checked before its
//! first step (`#2225`): a table whose store cannot be opened stops the run
//! there, with the store file named, instead of falling back to the frozen
//! loader in the middle of the run.
//!
//! The store directory is pointed at a regular file, so no store can be
//! opened or built under it. One test per file: the store options are read
//! from the environment when the microphysics are built.

use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::run::evolve;
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

#[test]
fn a_table_whose_store_cannot_be_opened_stops_the_run_before_the_first_step() {
    let blocker = std::env::temp_dir()
        .join(format!("eos_tables_start_{}", std::process::id()));
    std::fs::write(&blocker, b"not a directory").expect("blocker file");
    std::env::set_var("SPYRES_NEXT_EOS_STORE", &blocker);
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1e6 * YEAR;
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let mut steps = 0;
    let r = evolve::<Exact>(&cfg, start, 0.0, 4, |_, _, _| steps += 1);
    let _ = std::fs::remove_file(&blocker);
    let msg = match r {
        Ok(_) => panic!("the run went on without its EOS tables"),
        Err(e) => e.to_string(),
    };
    assert_eq!(steps, 0, "a step ran before the tables were checked");
    assert!(
        msg.contains("FreeEOS table mesa-FreeEOS_")
            && msg.contains(&blocker.display().to_string())
            && msg.contains(".tiles"),
        "the error does not name the table and its store file: {msg}"
    );
}
