//! A network file in the case's work directory is read before the bundled
//! networks, as MESA's `do_read_net_file` reads `<dir>/<file>`, then
//! `<dir>/nets/<file>`, then `data/net_data/nets/<file>`
//! (`net/private/net_initialize.f90:286-302`), and a network read from
//! the work directory never comes from the network image.
use spyres_next_net::a21::A21Balance;
use spyres_next_net::provider::CompiledNetwork;
use std::path::{Path, PathBuf};

const FOUR: &str = "add_isos(\n   h1\n   he4\n   c12\n   o16\n)\n";

/// A fresh empty directory for one test.
fn work_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "spyres-next-net-in-dir-{}-{tag}",
        std::process::id()
    ));
    std::fs::create_dir_all(d.join("nets")).unwrap();
    d
}

fn clean(d: &Path, files: &[&str]) {
    for f in files {
        std::fs::remove_file(d.join(f)).unwrap();
    }
    std::fs::remove_dir(d.join("nets")).unwrap();
    std::fs::remove_dir(d).unwrap();
}

fn load(name: &str, dir: Option<&Path>) -> CompiledNetwork {
    CompiledNetwork::from_name_in_dir_with_tables(
        name,
        dir,
        &[],
        A21Balance::default(),
    )
    .unwrap_or_else(|e| panic!("{name}: {}", e.0))
}

#[test]
fn local_file_wins_over_the_bundled_network_of_the_same_name_without_the_image()
{
    let d = work_dir("same-name");
    std::fs::write(d.join("basic.net"), FOUR).unwrap();
    let local = load("basic.net", Some(&d));
    clean(&d, &["basic.net"]);
    let bundled = load("basic.net", None);
    assert_eq!(bundled.n_species(), 8);
    assert_eq!(local.n_species(), 4);
    assert_eq!(local.general_info().num_reactions, 0);
    assert!(
        !local.uses_image(),
        "a local network must not use the image"
    );
}

#[test]
fn local_file_under_nets_is_read_when_the_top_level_file_is_absent() {
    let d = work_dir("nets-sub");
    std::fs::write(d.join("nets").join("basic.net"), FOUR).unwrap();
    let local = load("basic.net", Some(&d));
    clean(&d, &["nets/basic.net"]);
    assert_eq!(local.n_species(), 4);
    assert!(!local.uses_image());
}

#[test]
fn network_not_bundled_loads_from_the_work_directory_only() {
    let d = work_dir("not-bundled");
    let name = "spyres_next_local_only.net";
    std::fs::write(d.join(name), FOUR).unwrap();
    let local = load(name, Some(&d));
    let missing = CompiledNetwork::from_name_in_dir_with_tables(
        name,
        Some(Path::new("/nonexistent-spyres-dir")),
        &[],
        A21Balance::default(),
    );
    clean(&d, &[name]);
    assert_eq!(local.n_species(), 4);
    assert!(missing.is_err(), "no local file and not bundled must fail");
}

#[test]
fn work_directory_without_local_files_gives_the_bundled_network_and_image_choice(
) {
    let d = work_dir("empty");
    let in_dir = load("basic.net", Some(&d));
    clean(&d, &[]);
    let plain = load("basic.net", None);
    assert_eq!(in_dir.n_species(), plain.n_species());
    assert_eq!(in_dir.uses_image(), plain.uses_image());
    assert_eq!(
        in_dir.general_info().num_reactions,
        plain.general_info().num_reactions
    );
}
