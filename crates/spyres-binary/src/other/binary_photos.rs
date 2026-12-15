// SPDX-License-Identifier: GPL-3.0-or-later
//! Default hooks for binary photo I/O (`binary/other/mod_other_binary_photos.f90`).

use std::io::{Read, Write};

use spyres_star::StarError;

/// Default null hook for writing extra binary photo data
/// (`binary/other/mod_other_binary_photos.f90:33-37`).
pub fn default_other_binary_photo_write<W: Write>(
    _binary_id: i32,
    _writer: &mut W,
) -> Result<(), StarError> {
    Ok(())
}

/// Default null hook for reading extra binary photo data
/// (`binary/other/mod_other_binary_photos.f90:40-46`).
pub fn default_other_binary_photo_read<R: Read>(
    _binary_id: i32,
    _reader: &mut R,
) -> Result<(), StarError> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::{
        default_other_binary_photo_read, default_other_binary_photo_write,
    };

    #[test]
    fn smoke_default_other_binary_photos() {
        let mut buf = Vec::new();
        default_other_binary_photo_write(1, &mut buf).unwrap();
        let mut reader = Cursor::new(buf);
        default_other_binary_photo_read(1, &mut reader).unwrap();
    }
}
