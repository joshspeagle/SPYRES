// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `io/stepdump.rs` (`#[cfg(test)] #[path]`).

use super::*;

fn selector(first: Option<usize>, occurrence: usize, stage: usize) -> Selector {
    Selector {
        first_model: first.unwrap_or(0),
        first_set: first.is_some(),
        occurrence,
        stage_sel: stage,
        run_count: 0,
        stage_counted: false,
        prev_model: [None; MAX_IDS],
        crossings: [0; MAX_IDS],
        last_seen: [None; MAX_IDS],
    }
}

#[test]
fn test_note_restart_reports_each_drop_once_and_ignores_repeats() {
    let mut sel = selector(Some(70), 1, 0);
    let seen = [1, 2, 2, 84, 1, 1, 2].map(|m| sel.note_restart(0, m));
    assert_eq!(seen, [None, None, None, None, Some(84), None, None]);
}

#[test]
fn test_note_restart_without_stage_selector_ignores_stage_boundaries() {
    let mut sel = selector(Some(1_000_000), 1, 0);
    assert!(sel.count_stage());
    assert_eq!([1, 9].map(|m| sel.note_restart(0, m)), [None, None]);
    sel.stage_counted = false;
    assert!(sel.count_stage());
    sel.forget_seen();
    let seen = [1, 4, 2].map(|m| sel.note_restart(0, m));
    assert_eq!(seen, [None, None, Some(4)]);
    assert_eq!(sel.run_count, 2);
}

#[test]
fn test_note_restart_skips_unselected_stages_and_resets_per_process() {
    let mut sel = selector(None, 1, 2);
    assert!(sel.count_stage());
    assert_eq!([5, 1].map(|m| sel.note_restart(0, m)), [None, None]);
    sel.stage_counted = false;
    assert!(sel.count_stage());
    sel.reset_models();
    let seen = [5, 1].map(|m| sel.note_restart(0, m));
    assert_eq!(seen, [None, Some(5)]);
}

#[test]
fn test_admit_opens_window_at_second_rise_of_model_number() {
    let mut sel = selector(Some(70), 2, 0);
    // First phase climbs through 70; the second restarts and rises again.
    let first_phase = [68, 69, 70, 71].map(|m| sel.admit(0, m));
    assert_eq!(first_phase, [false; 4]);
    let second_phase = [1, 2, 69, 70, 71].map(|m| sel.admit(0, m));
    assert_eq!(second_phase, [false, false, false, true, true]);
}

#[test]
fn test_admit_counts_restart_landing_at_first_model_as_new_crossing() {
    // Relax phase 1..4, then the evolve phase restarts at model 1: with
    // first model 1 the restart is the second crossing.
    let mut sel = selector(Some(1), 2, 0);
    let relax = [1, 2, 3, 4].map(|m| sel.admit(0, m));
    assert_eq!(relax, [false; 4]);
    let evolve = [1, 2, 3].map(|m| sel.admit(0, m));
    assert_eq!(evolve, [true; 3]);
    assert_eq!(sel.crossings[0], 2);
}

#[test]
fn test_admit_counts_restart_above_first_model_once_per_drop() {
    // A restart from 40 down to 20 with first model 10 is a crossing; the
    // rise that follows is not another one.
    let mut sel = selector(Some(10), 2, 0);
    let first = [9, 10, 40].map(|m| sel.admit(0, m));
    assert_eq!(first, [false; 3]);
    let second = [20, 21, 22].map(|m| sel.admit(0, m));
    assert_eq!(second, [true; 3]);
    assert_eq!(sel.crossings[0], 2);
}

#[test]
fn test_admit_restart_below_first_model_counts_only_at_the_next_rise() {
    let mut sel = selector(Some(5), 3, 0);
    for m in [1, 5, 6, 2, 5, 6] {
        assert!(!sel.admit(0, m));
    }
    assert_eq!(sel.crossings[0], 2);
    // A repeated model number (a retry or redo) is not a crossing.
    assert!(!sel.admit(0, 6));
    assert_eq!(sel.crossings[0], 2);
}

#[test]
fn test_admit_counts_crossings_per_star_slot() {
    let mut sel = selector(Some(1), 2, 0);
    for m in [1, 2, 1] {
        sel.admit(0, m);
    }
    assert_eq!(sel.crossings[0], 2);
    assert_eq!(sel.crossings[1], 0);
    assert!(!sel.admit(1, 1));
    assert_eq!(sel.crossings[1], 1);
}

#[test]
fn test_admit_without_first_model_admits_every_model() {
    let mut sel = selector(None, 3, 0);
    assert!([0, 1, 2].iter().all(|&m| sel.admit(0, m)));
}

#[test]
fn test_admit_dumps_only_the_selected_stage() {
    let mut sel = selector(None, 1, 2);
    assert!(sel.count_stage());
    assert!(!sel.admit(0, 1));
    sel.stage_counted = false;
    assert!(sel.count_stage());
    assert!(sel.admit(0, 1));
    assert!(!sel.count_stage());
}

#[test]
fn test_push_hex_matches_fortran_z16_16_upper_case_with_leading_zeros() {
    let mut s = String::new();
    push_hex(&mut s, 1.0);
    push_hex(&mut s, -0.0);
    push_hex(&mut s, 0.0);
    assert_eq!(s, " 3FF0000000000000 8000000000000000 0000000000000000");
}

#[test]
fn test_push_line_orders_ints_hex_values_then_tail_ints() {
    let mut s = String::new();
    push_line(&mut s, "CORR", 1, 7, &[2], &[1.0, -2.0], &[734, -1]);
    assert_eq!(s, "CORR 1 7 2 3FF0000000000000 C000000000000000 734 -1\n");
}

#[test]
fn test_named_mask_emits_each_solver_header_once_per_stage() {
    let mut mask = [0_u8; MAX_IDS];
    let mut seen = [1_u8, 2, 1, 2].map(|k| should_emit_names(&mut mask, 0, k));
    assert_eq!(seen, [true, true, false, false]);
    // Independent star slot emits its own headers once.
    assert!(should_emit_names(&mut mask, 1, 1));
    assert!(!should_emit_names(&mut mask, 1, 1));
    // Stage boundary reset clears per-process header flags as Fortran does.
    mask = [0_u8; MAX_IDS];
    seen = [1_u8, 2, 1, 2].map(|k| should_emit_names(&mut mask, 0, k));
    assert_eq!(seen, [true, true, false, false]);
}

struct TempStepdumpGuard {
    path: std::path::PathBuf,
}

impl TempStepdumpGuard {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "spyres_io_stepdump_{tag}_{}.tmp",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        Self { path }
    }
}

impl Drop for TempStepdumpGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn dump_state_with_nstars(
    guard: &TempStepdumpGuard,
    first: Option<usize>,
    stage_sel: usize,
    run_count: usize,
    nmax: usize,
    nstars: usize,
) -> DumpState {
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&guard.path)
        .expect("open temp stepdump");
    let mut sel = selector(first, 1, stage_sel);
    sel.run_count = run_count;
    DumpState {
        file,
        nmax,
        nstars,
        sel,
        nseen: [0; MAX_IDS],
        last_model: [None; MAX_IDS],
        named_mask: [0; MAX_IDS],
        finished: [false; MAX_IDS],
        done: false,
    }
}

fn dump_state(
    guard: &TempStepdumpGuard,
    first: Option<usize>,
    stage_sel: usize,
    run_count: usize,
    nmax: usize,
) -> DumpState {
    dump_state_with_nstars(guard, first, stage_sel, run_count, nmax, 1)
}

#[test]
fn test_stage_dump_complete_for_selected_stage() {
    let guard = TempStepdumpGuard::new("sel_stage");
    let mut st = dump_state(&guard, Some(50), 2, 1, 3);
    assert!(!st.is_stage_dump_complete());
    st.sel.run_count = 2;
    assert!(st.is_stage_dump_complete());
}

#[test]
fn test_stage_dump_complete_for_unselected_start_of_run_dump() {
    let guard = TempStepdumpGuard::new("start_of_run");
    let mut st = dump_state(&guard, None, 0, 1, 3);
    assert!(!st.is_stage_dump_complete());

    // Partial star recording keeps later stages open.
    st.nseen[0] = 2;
    assert!(!st.is_stage_dump_complete());

    // Single star reaching nmax closes even before `done` is written.
    st.nseen[0] = 3;
    assert!(st.is_stage_dump_complete());

    // Multi-star waits until every recorded star reaches nmax.
    st.nseen[1] = 2;
    assert!(!st.is_stage_dump_complete());
    st.nseen[1] = 3;
    assert!(st.is_stage_dump_complete());

    // Once `done` is recorded, completion holds regardless of counts.
    st.nseen = [0; MAX_IDS];
    st.done = true;
    assert!(st.is_stage_dump_complete());
}

#[test]
fn test_stage_dump_complete_stays_false_for_unselected_first_window() {
    let guard = TempStepdumpGuard::new("first_window");
    let mut st = dump_state(&guard, Some(70), 0, 1, 3);
    st.nseen[0] = 3;
    st.done = true;
    assert!(!st.is_stage_dump_complete());
}

#[test]
fn test_stage_dump_complete_returns_false_when_stepdump_is_unset() {
    if std::env::var_os("SPYRES_STEPDUMP").is_none() {
        assert!(!stage_dump_complete());
    }
}

fn dummy_names() -> (Vec<String>, Vec<String>, usize, usize, usize) {
    (
        vec![String::from("lnd")],
        vec![String::from("equ")],
        1,
        0,
        1,
    )
}

fn emit_call(st: &mut DumpState, id: usize, model: usize) {
    st.record_with(id, 1, model, dummy_names, |buf, star_id, is_new| {
        let flag = usize::from(is_new);
        let _ = writeln!(buf, "CALL {star_id} {model} {flag}");
    });
}

#[test]
fn test_record_with_nstars_1_closes_on_star_1_and_stops_later_stars() {
    let guard = TempStepdumpGuard::new("nstars1");
    let mut st = dump_state_with_nstars(&guard, None, 0, 0, 2, 1);

    emit_call(&mut st, 1, 1);
    emit_call(&mut st, 1, 2);
    assert!(!st.done);

    // Star 1's 3rd model hits nmax=2 and emits DONE when nstars=1.
    emit_call(&mut st, 1, 3);
    assert!(st.finished[0]);
    assert!(st.done);

    // Subsequent star 2 calls must not append records past DONE.
    emit_call(&mut st, 2, 1);
    let text = std::fs::read_to_string(&guard.path).expect("read dump");
    assert!(text.ends_with("DONE\n"));
    assert!(!text.contains("NAMES 2"));
    assert!(!text.contains("CALL 2"));
}

#[test]
fn test_record_with_nstars_2_waits_when_star_1_finishes_before_star_2() {
    let guard = TempStepdumpGuard::new("nstars2_seq");
    let mut st = dump_state_with_nstars(&guard, None, 0, 0, 2, 2);

    // Star 1 runs models 1..=4 (such as relax_Z before star 2 starts).
    emit_call(&mut st, 1, 1);
    emit_call(&mut st, 1, 2);
    emit_call(&mut st, 1, 3);
    assert!(st.finished[0]);
    assert!(!st.done, "DONE must wait for star 2");
    assert!(!st.is_stage_dump_complete());

    // Relax restart on star 1 back to model 2 must not re-dump model 2.
    emit_call(&mut st, 1, 1);
    emit_call(&mut st, 1, 2);
    assert!(!st.done);

    // Star 2 dumps its 2 models, then closes on model 3 with DONE.
    emit_call(&mut st, 2, 1);
    emit_call(&mut st, 2, 2);
    assert!(
        !st.done,
        "DONE must not emit before star 2 finishes model 2"
    );
    assert!(st.is_stage_dump_complete());
    emit_call(&mut st, 2, 3);
    assert!(st.finished[1]);
    assert!(st.done);

    let text = std::fs::read_to_string(&guard.path).expect("read dump");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.iter().filter(|&&l| l == "DONE").count(), 1);
    let done_idx = lines.iter().position(|&l| l == "DONE").unwrap();
    let call2_idx = lines
        .iter()
        .rposition(|l| l.starts_with("CALL 2 "))
        .unwrap();
    assert!(done_idx > call2_idx);
    assert_eq!(lines.iter().filter(|l| l.starts_with("CALL 1 ")).count(), 2);
    assert_eq!(lines.iter().filter(|l| l.starts_with("CALL 2 ")).count(), 2);
}

#[test]
fn test_record_with_nstars_2_closes_when_star_1_reenters_after_star_2() {
    let guard = TempStepdumpGuard::new("nstars2_reenter");
    let mut st = dump_state_with_nstars(&guard, None, 0, 0, 1, 2);

    emit_call(&mut st, 1, 1);
    emit_call(&mut st, 1, 2);
    assert!(st.finished[0]);
    assert!(!st.done);

    // Star 2 takes exactly 1 model and control returns to star 1.
    emit_call(&mut st, 2, 1);
    assert!(!st.done);
    emit_call(&mut st, 1, 3);
    assert!(st.done);

    let text = std::fs::read_to_string(&guard.path).expect("read dump");
    assert!(text.ends_with("DONE\n"));
}

#[test]
fn test_stage_dump_complete_waits_for_all_expected_stars() {
    let guard = TempStepdumpGuard::new("nstars2_complete");
    let mut st = dump_state_with_nstars(&guard, None, 0, 1, 3, 2);
    st.nseen[0] = 3;
    assert!(!st.is_stage_dump_complete());
    st.nseen[1] = 2;
    assert!(!st.is_stage_dump_complete());
    st.nseen[1] = 3;
    assert!(st.is_stage_dump_complete());
}

#[test]
fn test_parse_nstars_value_accepts_valid_and_rejects_invalid() {
    assert_eq!(parse_nstars_value("1"), Ok(1));
    assert_eq!(parse_nstars_value(" 2 "), Ok(2));
    assert_eq!(parse_nstars_value(&MAX_IDS.to_string()), Ok(MAX_IDS));
    for bad in [
        "",
        "   ",
        "0",
        "-1",
        "abc",
        "1.5",
        &format!("{}", MAX_IDS + 1),
    ] {
        let err = parse_nstars_value(bad)
            .expect_err(&format!("expected error for {bad:?}"));
        assert!(err.contains("SPYRES_STEPDUMP_NSTARS"), "{err}");
    }
}
