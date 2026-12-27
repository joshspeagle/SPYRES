// SPDX-License-Identifier: GPL-3.0-or-later
//! The case's `run_star_extras.f90` in the case intake (`#2225`): the run
//! accepts it without a word only when it is one of MESA's own template
//! files, which do nothing the engine lacks; any other extras file is
//! refused under the name `run_star_extras` unless a hook declaration
//! written from that very file is attached
//! ([`super::CaseConfig::apply_declaration`]).
//!
//! The file is identified by [`extras_digest`]. Include files that MESA
//! ships (`star/job/*.inc`) are pinned by the release; include files of
//! the case's own directory are part of the digest.

use std::path::{Path, PathBuf};

use super::{Class, Line};

/// The allowance name of every extras refusal.
pub const KEY: &str = "run_star_extras";

/// Name of the intake line that reports the extras file.
pub const LINE: &str = "run_star_extras.f90";

/// The output every extras file that includes MESA's test-suite hooks
/// writes and the run does not.
pub const TESTHUB: &str = "testhub.yml (star/job/test_suite_extras.inc:16-57)";

/// SHA-256 of the template extras files of the MESA `26.4.1` star test
/// suite: each was read by hand (`#2225`, hooks survey) and does nothing
/// but return `keep_going`, add no columns, and call MESA's test-suite
/// hooks, which write only `testhub.yml`. The variants differ in quoting,
/// unused declarations, an `extras_start_step` that returns 0, or a
/// condition guarded by `.false.`.
pub const TEMPLATE_SHA256: [&str; 15] = [
    "123f190ac49a963a92e5618098f95123fd9f7da5ed93c596d624304c868d0c63",
    "18600936baa36890ffcc3a2f9f68e93980c792b4dc3823ff8aaa0fb53a3eeedd",
    "1c1c8bd78b797365571d6d4b909deefe7d0a6c6c16002b9858a4ecd693d1b012",
    "2e5b78c28eafc0b68049d683b73d4d4e82d62435987032db3373b993fa81bd61",
    "53832853bfd61082cd4cd18adb48ab480e3d555039c5a03759398a9545a3d854",
    "5b42bc48014805003921935e1d0da8f2bb9d1e838521bd6a91984b52c93142ee",
    "5d35c0bbc9ee086234f876db4851bcdb76a150750e40305041febc3a21a5123d",
    "6a1c282cd6cf973059932fcc85c6560ba8da7901e3f441e08d03bd9c529c2801",
    "800069efb94425f643701b00c7be7e55444b879721d6b402d0cb49964f102fbd",
    "8491216ce05aa2c1e16a1beb7cdcdb6cbae7cea263ee122a9c5b2172e6230872",
    "8b138bab45e00c4a38eeaecc4324561a1a7e6c80e2188057a86c3a12c8dac44f",
    "b000fa2019c4c78df2e7c11c994b9e812b9f35f9db4c1720cbf48767b6ba48b8",
    "b8f2a205fd4fc159b62c8b6c8c3a85c83ffb1f3a9ffbe734af33c7ab59c84017",
    "dfc516d5859f1a545a5c6cf6bf6b9a4bf5364cd8449eebee2654a771120ebd8e",
    "e75a16c516bb9d30b6745fbf34f5459ff6e230af4c40495a78e99bc9d2922cb8",
];

/// The case's extras file and the case-local files it includes, as read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtrasFiles {
    /// `src/run_star_extras.f90`.
    pub main: PathBuf,
    /// Case-local include files reached from it, sorted by path.
    pub local: Vec<PathBuf>,
    /// [`extras_digest`] of them.
    pub digest: String,
    /// Whether the file includes MESA's `test_suite_extras.inc`.
    pub test_suite: bool,
}

/// The `include` targets of Fortran source `text`, comments dropped.
fn includes(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|l| {
            let code = l.split('!').next().unwrap_or("").trim();
            let rest = code
                .get(..7)
                .filter(|h| h.eq_ignore_ascii_case("include"))
                .map(|_| code[7..].trim_start())?;
            let q = rest.chars().next().filter(|c| *c == '"' || *c == '\'')?;
            let body = &rest[1..];
            body.find(q).map(|end| body[..end].to_owned())
        })
        .collect()
}

/// Reads the extras of the case in directory `case_dir`: its
/// `src/run_star_extras.f90` and every include file found, as gfortran
/// looks, beside the including file or in `src/`, recursively. The
/// digest is the SHA-256 of `run_star_extras.f90` when it includes no
/// case-local file, and otherwise the SHA-256 of, for each file in turn
/// (the main file, then the local files sorted by path), its path
/// relative to `src/`, a NUL byte, its length in decimal, a NUL byte and
/// its bytes.
///
/// # Errors
/// When `src/run_star_extras.f90`, or a file it includes, cannot be read.
pub fn read_extras(case_dir: &Path) -> Result<ExtrasFiles, String> {
    let src = case_dir.join("src");
    let main = src.join("run_star_extras.f90");
    let text =
        std::fs::read(&main).map_err(|e| format!("{}: {e}", main.display()))?;
    let test_suite = includes(&String::from_utf8_lossy(&text))
        .iter()
        .any(|i| i == "test_suite_extras.inc");
    let mut local: Vec<PathBuf> = Vec::new();
    let mut queue = vec![(main.clone(), text.clone())];
    while let Some((path, bytes)) = queue.pop() {
        let dir = path.parent().map_or_else(|| src.clone(), Path::to_path_buf);
        for inc in includes(&String::from_utf8_lossy(&bytes)) {
            let found = [dir.join(&inc), src.join(&inc)]
                .into_iter()
                .find(|p| p.is_file());
            if let Some(p) = found {
                if !local.contains(&p) {
                    let b = std::fs::read(&p)
                        .map_err(|e| format!("{}: {e}", p.display()))?;
                    local.push(p.clone());
                    queue.push((p, b));
                }
            }
        }
    }
    local.sort();
    let digest = if local.is_empty() {
        crate::sha256::hex_digest(&text)
    } else {
        let mut all = Vec::new();
        for p in std::iter::once(&main).chain(&local) {
            let b = std::fs::read(p)
                .map_err(|e| format!("{}: {e}", p.display()))?;
            let rel = p.strip_prefix(&src).unwrap_or(p);
            all.extend_from_slice(rel.to_string_lossy().as_bytes());
            all.push(0);
            all.extend_from_slice(b.len().to_string().as_bytes());
            all.push(0);
            all.extend_from_slice(&b);
        }
        crate::sha256::hex_digest(&all)
    };
    Ok(ExtrasFiles {
        main,
        local,
        digest,
        test_suite,
    })
}

/// [`read_extras`]'s digest.
///
/// # Errors
/// As [`read_extras`].
pub fn extras_digest(case_dir: &Path) -> Result<String, String> {
    read_extras(case_dir).map(|f| f.digest)
}

/// The words of `words` (lower case) named outside comments in the
/// Fortran files (`.f90`, `.f`, `.inc`) of the case's `src` folder, each
/// as `"<word> (<file>)"`, sorted.
///
/// # Errors
///
/// The case's `src/run_star_extras.f90` cannot be read: what the extras
/// do is then not known.
pub(crate) fn mentions(
    case_dir: &Path,
    words: &[&str],
) -> Result<Vec<String>, String> {
    let src = case_dir.join("src");
    let main = src.join("run_star_extras.f90");
    std::fs::read_to_string(&main)
        .map_err(|e| format!("{}: {e}", main.display()))?;
    let dir = std::fs::read_dir(&src)
        .map_err(|e| format!("{}: {e}", src.display()))?;
    let mut files: Vec<PathBuf> =
        dir.filter_map(Result::ok).map(|e| e.path()).collect();
    files.sort();
    let mut found = std::collections::BTreeSet::new();
    for f in files {
        let fortran = f
            .extension()
            .is_some_and(|e| e == "f90" || e == "inc" || e == "f");
        if !fortran {
            continue;
        }
        let text = std::fs::read_to_string(&f)
            .map_err(|e| format!("{}: {e}", f.display()))?
            .to_ascii_lowercase();
        let name = f
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        for line in text.lines() {
            let code = line.split('!').next().unwrap_or("");
            for w in words {
                if code.contains(w) {
                    found.insert(format!("{w} ({name})"));
                }
            }
        }
    }
    Ok(found.into_iter().collect())
}

/// The intake lines for the extras of the case whose header inlist is
/// `header`: the extras file itself (MESA's template, or refused), and
/// `testhub.yml` as output missing when the file calls MESA's test-suite
/// hooks.
pub(super) fn gate_lines(header: &Path) -> Vec<Line> {
    let case_dir = header.parent().map_or_else(PathBuf::new, Path::to_path_buf);
    let line = |value: String, source: String, class: Class| Line {
        group: "extras",
        name: LINE.to_owned(),
        value,
        source,
        class,
    };
    let src_dir = case_dir.join("src");
    let main = src_dir.join("run_star_extras.f90");
    if src_dir.is_dir()
        && matches!(
            std::fs::metadata(&main),
            Err(ref e) if e.kind() == std::io::ErrorKind::NotFound
        )
    {
        return vec![line(
            "(absent)".to_owned(),
            src_dir.display().to_string(),
            Class::Honoured(
                "no src/run_star_extras.f90 in case directory; MESA default \
                 extras do nothing the run lacks"
                    .to_owned(),
            ),
        )];
    }
    let files = match read_extras(&case_dir) {
        Ok(f) => f,
        Err(e) => {
            return vec![line(
                "(none)".to_owned(),
                case_dir.join("src").display().to_string(),
                Class::Refused {
                    key: KEY.to_owned(),
                    why: format!(
                        "no readable run_star_extras.f90 in the case \
                         directory ({e}); it is not assumed to be a template"
                    ),
                },
            )]
        }
    };
    let source = files.main.display().to_string();
    let class = if TEMPLATE_SHA256.contains(&files.digest.as_str()) {
        Class::Honoured(
            "MESA's template extras: they do nothing the run lacks".to_owned(),
        )
    } else {
        Class::Refused {
            key: KEY.to_owned(),
            why: format!(
                "not one of MESA's template extras files{}, and no hook \
                 declaration for it is attached",
                if files.local.is_empty() {
                    String::new()
                } else {
                    format!(
                        " (with {} case-local include files)",
                        files.local.len()
                    )
                }
            ),
        }
    };
    let mut out = vec![line(files.digest.clone(), source.clone(), class)];
    if files.test_suite {
        out.push(Line {
            group: "extras",
            name: "testhub.yml".to_owned(),
            value: String::new(),
            source,
            class: Class::OutputMissing(format!("not written: {TESTHUB}")),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{gate_lines, includes, Class, KEY, LINE};

    #[test]
    fn includes_reads_both_quotes_and_drops_comments() {
        let t = "      include \"a.inc\"\n  INCLUDE 'b/c.inc' ! x\n! include 'no'\n  call include_x()\n";
        assert_eq!(includes(t), vec!["a.inc".to_owned(), "b/c.inc".to_owned()]);
    }

    #[test]
    fn missing_extras_file_uses_default_only_when_src_dir_exists() {
        let pid = std::process::id();
        let base = std::env::temp_dir().join(format!("spyres_extras_{pid}"));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let bare = gate_lines(&base.join("inlist"));
        assert_eq!(bare.len(), 1);
        assert!(matches!(
            &bare[0].class,
            Class::Refused { key, why }
                if key == KEY && why.contains("not assumed to be a template")
        ));

        std::fs::create_dir_all(base.join("src")).unwrap();
        let absent = gate_lines(&base.join("inlist"));
        assert_eq!(absent.len(), 1);
        assert_eq!(absent[0].name, LINE);
        assert_eq!(absent[0].value, "(absent)");
        assert!(matches!(absent[0].class, Class::Honoured(_)));

        let custom = base.join("src").join("run_star_extras.f90");
        std::fs::write(&custom, "module run_star_extras\nend module\n")
            .unwrap();
        let refused = gate_lines(&base.join("inlist"));
        assert_eq!(refused.len(), 1);
        assert!(matches!(
            &refused[0].class,
            Class::Refused { key, .. } if key == KEY
        ));

        let _ = std::fs::remove_dir_all(&base);
    }
}
