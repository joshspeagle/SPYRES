// SPDX-License-Identifier: GPL-3.0-or-later
//! Records the build's engine stamp (`<commit>[+<hash>]`, or `"unknown"` when
//! built outside a git checkout) in `SPYRES_ENGINE_STAMP` for `run.txt`.
//!
//! For a dirty checkout (any staged or unstaged diff against `HEAD`, or any
//! untracked non-ignored file), appends `+` and the first 12 lowercase hex
//! digits of the SHA-256 of the changed content. Uses minimal
//! `cargo::rerun-if-changed` paths so unchanged consecutive builds do not
//! recompile downstream crates.

#[allow(dead_code)]
#[path = "src/sha256.rs"]
mod sha256;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const HASH_PREFIX_LEN: usize = 12;

fn emit_if_exists(path: &Path) {
    if path.exists() {
        println!("cargo::rerun-if-changed={}", path.display());
    }
}

/// Resolves `(gitdir, commondir)` for a plain repository or git worktree.
fn resolve_git_dirs(root: &Path) -> Option<(PathBuf, PathBuf)> {
    let dot_git = root.join(".git");
    if dot_git.is_dir() {
        return Some((dot_git.clone(), dot_git));
    }
    if !dot_git.is_file() {
        return None;
    }
    let text = fs::read_to_string(&dot_git).ok()?;
    let raw = text.lines().next()?.strip_prefix("gitdir:")?.trim();
    let gitdir_path = Path::new(raw);
    let gitdir = if gitdir_path.is_absolute() {
        gitdir_path.to_path_buf()
    } else {
        root.join(gitdir_path)
    };
    let commondir_file = gitdir.join("commondir");
    let commondir = if commondir_file.is_file() {
        let rel = fs::read_to_string(&commondir_file).ok()?;
        let p = Path::new(rel.trim());
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            gitdir.join(p)
        }
    } else {
        gitdir.clone()
    };
    Some((gitdir, commondir))
}

fn watch_git_state(root: &Path, gitdir: &Path, commondir: &Path) {
    let head = gitdir.join("HEAD");
    emit_if_exists(&head);
    emit_if_exists(&gitdir.join("index"));
    if let Ok(text) = fs::read_to_string(&head) {
        if let Some(symref) = text.trim().strip_prefix("ref:") {
            let ref_path = commondir.join(symref.trim());
            if ref_path.exists() {
                emit_if_exists(&ref_path);
            } else {
                emit_if_exists(&commondir.join("packed-refs"));
            }
        }
    }
    for rel in ["crates", "examples", "Cargo.toml", "Cargo.lock"] {
        emit_if_exists(&root.join(rel));
    }
}

fn git_bytes(root: &Path, args: &[&str]) -> Option<Vec<u8>> {
    let out = Command::new("git")
        .arg("-c")
        .arg("core.fsmonitor=false")
        .arg("-C")
        .arg(root)
        .args(args)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(out.stdout)
}

fn compute_stamp(root: &Path) -> String {
    let Some((gitdir, commondir)) = resolve_git_dirs(root) else {
        return String::from("unknown");
    };
    watch_git_state(root, &gitdir, &commondir);

    let Some(head_bytes) = git_bytes(root, &["rev-parse", "--short=9", "HEAD"])
    else {
        return String::from("unknown");
    };
    let Ok(head_str) = String::from_utf8(head_bytes) else {
        return String::from("unknown");
    };
    let commit = head_str.trim();
    if commit.is_empty() {
        return String::from("unknown");
    }

    let Some(diff) = git_bytes(
        root,
        &["diff", "--binary", "--no-ext-diff", "--no-color", "HEAD"],
    ) else {
        return String::from("unknown");
    };
    let Some(untracked_raw) =
        git_bytes(root, &["ls-files", "--others", "--exclude-standard", "-z"])
    else {
        return String::from("unknown");
    };

    let mut untracked: Vec<&[u8]> = untracked_raw
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .collect();
    untracked.sort();

    if diff.is_empty() && untracked.is_empty() {
        return commit.to_owned();
    }

    let mut payload = Vec::with_capacity(diff.len() + 64);
    payload.extend_from_slice(b"diff\0");
    payload.extend_from_slice(&(diff.len() as u64).to_be_bytes());
    payload.extend_from_slice(&diff);
    payload.extend_from_slice(b"\0untracked\0");
    for rel_bytes in untracked {
        payload.extend_from_slice(rel_bytes);
        payload.push(0);
        if let Ok(rel_str) = std::str::from_utf8(rel_bytes) {
            let full = root.join(rel_str);
            let body = if let Ok(meta) = fs::symlink_metadata(&full) {
                if meta.file_type().is_symlink() {
                    fs::read_link(&full)
                        .map(|t| {
                            t.as_os_str()
                                .to_string_lossy()
                                .into_owned()
                                .into_bytes()
                        })
                        .unwrap_or_default()
                } else if meta.file_type().is_file() {
                    fs::read(&full).unwrap_or_default()
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            payload.extend_from_slice(&(body.len() as u64).to_be_bytes());
            payload.extend_from_slice(&body);
        }
        payload.push(0);
    }
    let hex = sha256::hex_digest(&payload);
    format!("{commit}+{}", &hex[..HASH_PREFIX_LEN])
}

fn main() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|_| manifest_dir.join("../.."));
    println!("cargo::rerun-if-changed=build.rs");
    let stamp = compute_stamp(&root);
    println!("cargo::rustc-env=SPYRES_ENGINE_STAMP={stamp}");
}
