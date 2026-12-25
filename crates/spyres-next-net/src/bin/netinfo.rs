#![allow(
    clippy::case_sensitive_file_extension_comparisons,
    clippy::map_unwrap_or,
    clippy::uninlined_format_args
)]
//! Lab probe: which bundled networks the compiled prototype takes.
fn main() {
    let mut names: Vec<&String> =
        spyres_net::builtin_net_files().keys().collect();
    names.sort();
    for n in names {
        if !n.ends_with(".net") {
            continue;
        }
        let Ok(g) = spyres_net::NetGeneralInfo::from_name(n) else {
            continue;
        };
        let wl = g.weaklib_ids.iter().filter(|&&i| i > 0).count();
        let (iso, rx, wk, a21) = (
            g.num_isos,
            g.num_reactions,
            g.num_wk_reactions,
            g.doing_approx21,
        );
        let ok = spyres_next_net::provider::CompiledNetwork::new(
            std::sync::Arc::new(g),
        )
        .map(|_| "ok".to_string())
        .unwrap_or_else(|e| e.0.chars().take(60).collect());
        println!("{n}: isos {iso} reactions {rx} weak {wk} weaklib {} a21 {a21}: {ok}", wl);
    }
}
