// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of `stella/src/words.f` (`#172`).

/// Split ASCII-space-delimited words from `string` (`stella/src/words.f:1-33`).
///
/// Mirrors upstream `words(string, wordm, lwordm, nwordm)`:
/// - Trims trailing ASCII space (`' '`) characters first (`words.f:6-10`).
/// - Splits on runs of `' '` only (tabs/newlines are kept as word characters,
///   matching `string(i:i).EQ.' '` at `words.f:14,19`).
/// - Caps each word at 132 bytes (`dmword` width at `words.f:4,19`), starting
///   a new word if a contiguous non-space token exceeds 132 bytes.
#[must_use]
pub fn words(string: &str) -> Vec<String> {
    let bytes = string.as_bytes();
    let mut lstring = bytes.len();
    while lstring > 0 && bytes[lstring - 1] == b' ' {
        lstring -= 1;
    }

    let mut out = Vec::new();
    let mut i = 0_usize;
    while i < lstring {
        while i < lstring && bytes[i] == b' ' {
            i += 1;
        }
        let start = i;
        let mut lm = 0_usize;
        while i < lstring && bytes[i] != b' ' && lm < 132 {
            lm += 1;
            i += 1;
        }
        if lm > 0 {
            let slice = &bytes[start..start + lm];
            out.push(String::from_utf8_lossy(slice).into_owned());
        }
    }
    out
}
