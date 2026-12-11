// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1` `colors` data files packaged with the crate.
//!
//! The `colors` test cases name their filter sets, Vega spectrum and
//! atmosphere grid by paths under `$MESA_DIR/data/colors_data`
//! (`colors/defaults/colors.defaults:68-70`). The files those cases read are
//! embedded here byte for byte, each pinned to the SHA-256 digest of the MESA
//! `26.4.1` file, and addressed by the same path relative to `mesa_dir`. A
//! loader reads the file on disk when it exists and the embedded copy only
//! when the resolved path is exactly `mesa_dir` joined with one of these
//! paths, so a run reads the same bytes whether or not the MESA data tree is
//! installed. `flux_cube.bin` is stored in two consecutive pieces that
//! concatenate to the MESA file, which keeps each piece under the hosting
//! size limit.

use std::borrow::Cow;
use std::path::{Component, Path};

/// One embedded MESA data file.
#[derive(Debug)]
pub struct MesaDataFile {
    /// Path relative to `mesa_dir`, as MESA ships it.
    pub rel_path: &'static str,
    /// Lower-case hexadecimal SHA-256 digest of the MESA `26.4.1` file.
    pub sha256: &'static str,
    /// Consecutive pieces whose concatenation is the file.
    pub parts: &'static [&'static [u8]],
}

impl MesaDataFile {
    /// The file's bytes, borrowed when it is stored in one piece.
    #[must_use]
    pub fn bytes(&self) -> Cow<'static, [u8]> {
        match self.parts {
            [one] => Cow::Borrowed(one),
            parts => Cow::Owned(parts.concat()),
        }
    }

    /// The file's length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.parts.iter().map(|p| p.len()).sum()
    }

    /// Whether the file is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

macro_rules! mesa_file {
    ($rel:literal, $sha:literal) => {
        MesaDataFile {
            rel_path: $rel,
            sha256: $sha,
            parts: &[include_bytes!(concat!("../data/mesa_26.4.1/", $rel))],
        }
    };
}

/// Relative path of the `Kurucz2003all` binary flux cube.
pub const KURUCZ_FLUX_CUBE: &str =
    "data/colors_data/stellar_models/Kurucz2003all/flux_cube.bin";
/// Relative path of the Vega spectrum (`colors.defaults:70`).
pub const VEGA_FLAM: &str = "data/colors_data/stellar_models/vega_flam.csv";
/// Relative path of the Johnson filter set (`colors.defaults:68`).
pub const JOHNSON_DIR: &str = "data/colors_data/filters/Generic/Johnson";

/// Every embedded MESA `26.4.1` `colors` file.
pub static MESA_COLORS_DATA: &[MesaDataFile] = &[
    mesa_file!(
        "data/colors_data/filters/Generic/Johnson/Johnson",
        "f73a0a8041956129de2b804d33a655ace211f17b7429ff04d3c7b480fcc538c2"
    ),
    mesa_file!(
        "data/colors_data/filters/Generic/Johnson/B.dat",
        "f3ca3491522556bcc8d9b2ab6839b30c167acf75bb3f5326bea0ed1e9bc2bab0"
    ),
    mesa_file!(
        "data/colors_data/filters/Generic/Johnson/I.dat",
        "d12aeb5684c4ca320483bd13d3669ba71ee892a9168a0fd64e2b914e59d5741f"
    ),
    mesa_file!(
        "data/colors_data/filters/Generic/Johnson/J.dat",
        "2e59dd1aa18e84d147f6af463714f9717aad270cc2efc7a55253abe9de9dd419"
    ),
    mesa_file!(
        "data/colors_data/filters/Generic/Johnson/M.dat",
        "589eb2b96edd34f0a8a939aedc049e8c85b586ba1a727a06486211e35b120afe"
    ),
    mesa_file!(
        "data/colors_data/filters/Generic/Johnson/R.dat",
        "6cd6c2a07785ef394cc792a3e784b2168a04c61bed824f037f087afb7611086a"
    ),
    mesa_file!(
        "data/colors_data/filters/Generic/Johnson/U.dat",
        "13af54511f0bef3399b77cbd9a139aa398136e63a85715216584e7a0eeb7e7cd"
    ),
    mesa_file!(
        "data/colors_data/filters/Generic/Johnson/V.dat",
        "202779042cb4b0ddc43b00115314a90a59e5f41814dc906db833b57000e0bb9a"
    ),
    mesa_file!(
        "data/colors_data/filters/GAIA/GAIA/GAIA",
        "d913fc51963d8755759681b681032a1d91b9312486460aa4a56e59e3b7432e5b"
    ),
    mesa_file!(
        "data/colors_data/filters/GAIA/GAIA/G.dat",
        "282261457c1769c2c3e7405d8d441c7d2d0ebfa281d753dd5adc901deb4ee7a6"
    ),
    mesa_file!(
        "data/colors_data/filters/GAIA/GAIA/Gbp.dat",
        "357d1e501863df2b91d34a8d8f53aac1cf181d0e46eb50707dbdbee6a1611352"
    ),
    mesa_file!(
        "data/colors_data/filters/GAIA/GAIA/Grp.dat",
        "3dd359ef95c7c01c90a7e9d631e2620b7d5b18377c4976a5172bd265100586da"
    ),
    mesa_file!(
        "data/colors_data/filters/GAIA/GAIA/Grvs.dat",
        "402f33a439ea5205fbc058472ce9f7a51a425fe4547826b3ef2f8797180258f2"
    ),
    mesa_file!(
        "data/colors_data/stellar_models/vega_flam.csv",
        "f5d77623188ab923d63cbb67a76b6a575e04ffff5881c7eea7891a9502148478"
    ),
    mesa_file!(
        "data/colors_data/stellar_models/Kurucz2003all/lookup_table.csv",
        "fb708c913abc79d3140c5e23b290a416da45e3891605ee870de2d733e3c2663c"
    ),
    MesaDataFile {
        rel_path: KURUCZ_FLUX_CUBE,
        sha256:
            "5c4024fe292ad99ccf163b79a0affe9b7f34f06e4a495bfd99366384a26749bb",
        parts: &[
            include_bytes!(
                "../data/mesa_26.4.1/data/colors_data/stellar_models/\
                 Kurucz2003all/flux_cube.bin.part1"
            ),
            include_bytes!(
                "../data/mesa_26.4.1/data/colors_data/stellar_models/\
                 Kurucz2003all/flux_cube.bin.part2"
            ),
        ],
    },
];

/// The embedded file at `rel_path` (relative to `mesa_dir`).
#[must_use]
pub fn embedded(rel_path: &str) -> Option<&'static MesaDataFile> {
    MESA_COLORS_DATA.iter().find(|f| f.rel_path == rel_path)
}

/// The embedded file that `full_path` names: the one whose path is exactly
/// `mesa_dir` joined with its relative path, compared component by
/// component (so `a//b` and `a/b` name the same file, as they do on disk).
#[must_use]
pub fn embedded_for(
    full_path: &Path,
    mesa_dir: &str,
) -> Option<&'static MesaDataFile> {
    let full: Vec<Component<'_>> = full_path.components().collect();
    MESA_COLORS_DATA.iter().find(|f| {
        let cand = Path::new(mesa_dir.trim_end_matches(' ')).join(f.rel_path);
        cand.components().eq(full.iter().copied())
    })
}
