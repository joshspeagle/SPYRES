// SPDX-License-Identifier: GPL-3.0-or-later
//! Formatted record iterator and stateful stream tokenizer for `.net` and list files.

/// Lexical token produced by [`Tokenizer`] when parsing MESA `.net` and list
/// files, matching upstream MESA `utils_def` token codes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Token {
    /// Bare identifier or numeric literal token (`name_token`).
    Name(String),
    /// Single- or double-quoted string literal token (`string_token`).
    String(String),
    /// Opening parenthesis `'('` (`left_paren_token`).
    LeftParen,
    /// Closing parenthesis `')'` (`right_paren_token`).
    RightParen,
    /// Comma separator `','` (`comma_token`).
    Comma,
    /// End-of-stream marker (`eof_token`).
    Eof,
}

/// Formatted records of a text file as the gfortran runtime reads them:
/// a record ends at `\n`, at `\r\n` or at a lone `\r`, and the terminator
/// is not part of the record. A final record without a terminator is still a
/// record; a terminator at the very end does not start an empty one.
#[derive(Debug, Clone)]
pub struct Records<'a> {
    rest: &'a str,
}

impl<'a> Records<'a> {
    /// Records of `input`.
    #[must_use]
    pub const fn new(input: &'a str) -> Self {
        Self { rest: input }
    }
}

impl<'a> Iterator for Records<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        if self.rest.is_empty() {
            return None;
        }
        let bytes = self.rest.as_bytes();
        let Some(end) = bytes.iter().position(|&c| c == b'\n' || c == b'\r')
        else {
            let record = self.rest;
            self.rest = "";
            return Some(record);
        };
        let record = &self.rest[..end];
        let skip = if bytes[end] == b'\r' && bytes.get(end + 1) == Some(&b'\n')
        {
            2
        } else {
            1
        };
        self.rest = &self.rest[end + skip..];
        Some(record)
    }
}

/// Line buffer and string length the `.net` reader passes to `token`
/// (`character (len=256)`, `net/private/net_initialize.f90:276`).
pub const TOKEN_BUFFER_LEN: usize = 256;

/// Stateful stream tokenizer, `token` (`utils/public/utils_lib.f90:567-667`)
/// transcribed on bytes (#665).
///
/// Each record is read into a buffer of `buffer_len` bytes (a longer record
/// is cut), and `n = len_trim(buffer)` drops trailing blanks only. Records
/// end where the gfortran runtime ends a formatted record: at `\n`, at
/// `\r\n` and at a lone `\r` (compiler runtime behaviour of the MESA SDK's
/// gfortran 15.2.0, not MESA source), so a CR is never in the buffer. At the start
/// of a token, tabs, blanks and `&` are skipped and `!` ends the line;
/// `(`, `)` and `,` are single tokens; a quote starts a string that runs to
/// the matching quote or the end of the line, cut to `string_len`; anything
/// else starts a name that ends only before a blank, `(`, `)` or `,` (a tab,
/// `!`, `&` or quote inside a name stays in it), cut to `string_len`.
/// Returned names and strings omit the Fortran blank padding.
#[derive(Debug, Clone)]
pub struct Tokenizer<'a> {
    lines: Records<'a>,
    buffer: Vec<u8>,
    n: usize,
    i: usize,
    buffer_len: usize,
    string_len: usize,
}

impl<'a> Tokenizer<'a> {
    /// Create a [`Tokenizer`] over `input` with the `.net` reader's lengths
    /// ([`TOKEN_BUFFER_LEN`] for both the line buffer and the string).
    #[must_use]
    pub fn new(input: &'a str) -> Self {
        Self::with_lengths(input, TOKEN_BUFFER_LEN, TOKEN_BUFFER_LEN)
    }

    /// Create a [`Tokenizer`] with the caller's `len(buffer)` and
    /// `len(string)`.
    #[must_use]
    pub fn with_lengths(
        input: &'a str,
        buffer_len: usize,
        string_len: usize,
    ) -> Self {
        Self {
            lines: Records::new(input),
            buffer: Vec::new(),
            n: 0,
            i: 0,
            buffer_len,
            string_len,
        }
    }

    /// Mark the rest of the current record as read (`i >= n`), so the next
    /// [`Self::next_token`] starts on a new record. This is what a caller
    /// that overwrites `token`'s position argument `i` with a value past the
    /// record length gets (for example `load_user_weak_tables`,
    /// `rates/private/load_weak.f90:567`).
    pub fn skip_rest_of_record(&mut self) {
        self.i = self.n;
    }

    /// Blank byte `k` (1-based) of the current record and set the read
    /// position `i` to `i_read` bytes, as a caller does that writes
    /// `buffer(k:k) = ' '` and `i = ...` between calls to `token`
    /// (`do1` in `star/private/history_specs.f90:628-632`). The record
    /// length `n` is not recomputed, as upstream does not recompute it; a
    /// `k` past the stored record only touches the blank padding upstream
    /// and changes nothing here.
    pub fn blank_and_seek(&mut self, k: usize, i_read: usize) {
        if k >= 1 && k <= self.buffer.len() {
            self.buffer[k - 1] = b' ';
        }
        self.i = i_read;
    }

    /// Overwrite `token`'s position argument `i` (the 1-based last byte
    /// read from the buffer). A caller that reuses `i` as a loop variable
    /// between calls gets this (`load_user_weak_tables`,
    /// `rates/private/load_weak.f90:567-572`).
    pub fn set_position(&mut self, i: usize) {
        self.i = i;
    }

    /// `close(iounit)` while the caller keeps calling `token`: the text
    /// left in the buffer is still scanned, and the next record read fails,
    /// which `token` reports as end of file
    /// (`utils/public/utils_lib.f90:581-586`; `init_raw_rates_records`,
    /// `rates/private/rates_initialize.f90:573-575, 624-627`).
    pub fn close_unit(&mut self) {
        self.lines = Records::new("");
    }

    /// Advance and return the next [`Token`] in the stream, returning
    /// [`Token::Eof`] once the input is exhausted.
    pub fn next_token(&mut self) -> Token {
        loop {
            // `do while (i >= n)`: read lines until one has text (`:579-588`).
            while self.i >= self.n {
                let Some(line) = self.lines.next() else {
                    return Token::Eof;
                };
                let bytes = line.as_bytes();
                self.buffer.clear();
                self.buffer.extend_from_slice(
                    &bytes[..bytes.len().min(self.buffer_len)],
                );
                self.n = self
                    .buffer
                    .iter()
                    .rposition(|&c| c != b' ')
                    .map_or(0, |p| p + 1);
                self.i = 0;
            }
            // `token_loop` (`:589-665`), with `i` the 1-based last read byte.
            while self.i < self.n {
                self.i += 1;
                let c = self.buffer[self.i - 1];
                match c {
                    b'\t' | b' ' | b'&' => {}
                    b'!' => {
                        self.i = self.n;
                    }
                    b'(' => return Token::LeftParen,
                    b')' => return Token::RightParen,
                    b',' => return Token::Comma,
                    b'"' | b'\'' => {
                        let mut out = Vec::new();
                        loop {
                            self.i += 1;
                            if self.i > self.n
                                || self.buffer[self.i - 1] == c
                                || out.len() >= self.string_len
                            {
                                break;
                            }
                            out.push(self.buffer[self.i - 1]);
                        }
                        let text = String::from_utf8_lossy(&out);
                        return Token::String(
                            text.trim_end_matches(' ').to_owned(),
                        );
                    }
                    _ => {
                        let j1 = self.i;
                        let mut j2 = self.i;
                        while self.i < self.n {
                            let next = self.buffer[self.i];
                            if matches!(next, b' ' | b'(' | b')' | b',') {
                                break;
                            }
                            self.i += 1;
                            j2 = self.i;
                        }
                        let l = (j2 - j1 + 1).min(self.string_len);
                        let name = &self.buffer[j1 - 1..j1 - 1 + l];
                        return Token::Name(
                            String::from_utf8_lossy(name).into_owned(),
                        );
                    }
                }
            }
        }
    }
}

/// Tokenize an entire string into a sequence of [`Token`] values terminated by
/// [`Token::Eof`].
///
/// # Examples
/// ```
/// use spyres_utils::{tokenize, Token};
///
/// let tokens = tokenize("add_isos(ih1, ihe4) ! comment");
/// assert_eq!(
///     tokens,
///     vec![
///         Token::Name("add_isos".to_owned()),
///         Token::LeftParen,
///         Token::Name("ih1".to_owned()),
///         Token::Comma,
///         Token::Name("ihe4".to_owned()),
///         Token::RightParen,
///         Token::Eof,
///     ]
/// );
/// ```
#[must_use]
pub fn tokenize(input: &str) -> Vec<Token> {
    let mut lexer = Tokenizer::new(input);
    let mut tokens = Vec::new();
    loop {
        let tok = lexer.next_token();
        if tok == Token::Eof {
            tokens.push(tok);
            break;
        }
        tokens.push(tok);
    }
    tokens
}
