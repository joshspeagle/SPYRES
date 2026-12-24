//! The generated sources (`src/a21_trace.rs`, `src/a21_cats.rs`) equal
//! what their generators in `tools/` produce from the frozen sources, byte
//! for byte (#2228). Fails, rather than skips, when `python3` is missing.
use std::path::Path;
use std::process::Command;

fn check(script: &str) {
    let tools = Path::new(env!("CARGO_MANIFEST_DIR")).join("tools");
    let out = Command::new("python3")
        .arg("-B")
        .arg(tools.join(script))
        .arg("--check")
        .output()
        .expect("python3 is required to check the generated sources");
    assert!(
        out.status.success(),
        "{script} --check failed: {}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn symbolic_tracer_matches_its_generator_output() {
    check("gen_trace.py");
}

#[test]
fn category_port_matches_its_generator_output() {
    check("gen_cats.py");
}
