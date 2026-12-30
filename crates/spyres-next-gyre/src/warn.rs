// SPDX-License-Identifier: GPL-3.0-only
//! GYRE's `@:WARN(message)` macro (`gyre/gyre/src/include/gyre.inc:70-77`).
//!
//! The macro expands to two list-directed writes on `ERROR_UNIT`: the
//! location line `INFO at line <n> of <file>` and the message. gfortran's
//! list-directed output starts each record with one blank. Upstream's file
//! name is the absolute path of the `.fypp` source on the build machine;
//! the port writes the path relative to the MESA tree instead.

/// Write GYRE's `@:WARN` text for `file:line` and `message` to stderr.
pub fn warn(file: &str, line: u32, message: &str) {
    eprintln!(" INFO at line {line} of {file}");
    eprintln!(" {message}");
}
