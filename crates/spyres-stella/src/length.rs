// SPDX-License-Identifier: GPL-3.0-or-later
//! Trailing-space string length helper from `stella/src/length.f:1-9` (`#172`).

/// Return the trimmed byte length of `needle` after removing trailing ASCII
/// space (`' '`) characters, matching `INTEGER FUNCTION LENGTH(Needle)`.
#[must_use]
pub fn length(needle: &str) -> usize {
    let bytes = needle.as_bytes();
    let mut len = bytes.len();
    while len > 0 && bytes[len - 1] == b' ' {
        len -= 1;
    }
    len
}
