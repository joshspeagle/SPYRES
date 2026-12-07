// SPDX-License-Identifier: GPL-3.0-or-later
//! String-keyed (`IntegerDict`) and integer-pair-keyed (`IntegerIdict`)
//! dictionaries backed by MESA's verbatim AVL tree and `APHash` linear-probing
//! tables (`utils/private/utils_dict.f90`, `utils/private/utils_idict.f90`).

use crate::dict_avl::{do_integer_dict_map, AvlIntegerDict};
use crate::idict_avl::{do_integer_idict_map, AvlIntegerIdict};

/// Stored key length, `maxlen_key_string` (`utils/public/utils_def.f90:33`).
pub const MAXLEN_KEY_STRING: usize = 50;

/// String-keyed integer dictionary matching upstream MESA `integer_dict`.
///
/// `node% key = key` stores the key in `character(len=50)`, truncating a
/// longer key, and `node% key == key` compares with blank padding
/// (`utils/private/utils_dict.f90:101-141, 273-310`). So a key is stored as
/// its first 50 bytes without trailing blanks, a lookup key matches when it
/// equals that after removing trailing blanks (tabs are significant), and a
/// lookup key longer than 50 bytes after that never matches (#665).
/// Upstream's comment `error if len_trim(key) > maxlen_key_string`
/// (`utils/public/utils_lib.f90:677, 687`) is not implemented upstream;
/// the truncation is reproduced (deferred #677).
///
/// Entries are ordered by `LGT` (`>` on the left AVL child) and traversed
/// `left -> node -> right` (`utils/private/utils_dict.f90:56-82, 162`),
/// so [`IntegerDict::entries`] emits keys in descending order (#1109).
///
/// # Examples
/// ```
/// use spyres_utils::IntegerDict;
///
/// let mut dict = IntegerDict::new();
/// assert!(!dict.define_and_report_duplicates("he4", 1));
/// assert!(dict.define_and_report_duplicates("he4", 2));
/// assert_eq!(dict.lookup("he4"), Some(2));
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IntegerDict {
    inner: AvlIntegerDict,
}

impl IntegerDict {
    /// Construct an empty [`IntegerDict`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inner: AvlIntegerDict::new(),
        }
    }

    /// Define `key -> value` and return `true` if `key` was already present
    /// (`do_integer_dict_define` in `utils/private/utils_dict.f90:273-310`).
    ///
    /// Invalidates any existing open-addressed hash table and inserts into
    /// the AVL tree with `LGT(node.key, root.key)` on the left branch.
    pub fn define_and_report_duplicates(
        &mut self,
        key: &str,
        value: i64,
    ) -> bool {
        self.inner.define(key, value)
    }

    /// Define `key -> value`, overwriting any existing value
    /// (`integer_dict_define` in `utils/public/utils_lib.f90:682-690`).
    pub fn define(&mut self, key: &str, value: i64) {
        let _ = self.define_and_report_duplicates(key, value);
    }

    /// Build the `4 * cnt` open-addressed `APHash` lookup table if not already
    /// populated (`do_integer_dict_create_hash` in
    /// `utils/private/utils_dict.f90:313-346`, `integer_dict_create_hash` in
    /// `utils/public/utils_lib.f90:693-698`).
    ///
    /// # Errors
    /// Returns `Err` if the dictionary is empty (`ierr = -1` when
    /// `.not. associated(dict)`) or hash construction fails.
    pub fn create_hash(&mut self) -> Result<usize, String> {
        self.inner.create_hash()
    }

    /// Look up the integer value associated with `key` via the `APHash` table
    /// if present or AVL tree descent otherwise
    /// (`find_key_entry` in `utils/private/utils_dict.f90:101-141`).
    #[must_use]
    pub fn lookup(&self, key: &str) -> Option<i64> {
        self.inner.lookup(key)
    }

    /// Return the number of entries in the dictionary
    /// (`size_integer_dict` in `utils/private/utils_dict.f90:433-447`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Return `true` if the dictionary contains no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Return all `(key, value)` pairs in upstream descending tree-walk order
    /// (`do_get_dict_entries` in `utils/private/utils_dict.f90:56-82`,
    /// `get_dict_entries` in `utils/public/utils_lib.f90:734-740`, #1109).
    #[must_use]
    pub fn entries(&self) -> Vec<(String, i64)> {
        let mut out = Vec::with_capacity(self.len());
        let _ = do_integer_dict_map(&self.inner, &mut |k, v| {
            out.push((k.to_owned(), v));
            0
        });
        out
    }
}

/// Ordered integer-pair `(k1, k2)` dictionary matching upstream MESA
/// `integer_idict` (`utils/private/utils_idict.f90`).
///
/// Larger pairs go on the left AVL branch and [`IntegerIdict::entries`]
/// traverses `left -> node -> right`, emitting descending `(k1, k2, value)`
/// triples (#1109).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IntegerIdict {
    inner: AvlIntegerIdict,
}

impl IntegerIdict {
    /// Construct an empty [`IntegerIdict`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inner: AvlIntegerIdict::new(),
        }
    }

    /// Define `(k1, k2) -> value` and return `true` if `(k1, k2)` was already
    /// present (`do_integer_idict_define` in
    /// `utils/private/utils_idict.f90:275-312`).
    pub fn define_and_report_duplicates(
        &mut self,
        k1: i32,
        k2: i32,
        value: i32,
    ) -> bool {
        self.inner.define(k1, k2, value)
    }

    /// Define `(k1, k2) -> value`, overwriting any existing value
    /// (`integer_idict_define` in `utils/public/utils_lib.f90:761-769`).
    pub fn define(&mut self, k1: i32, k2: i32, value: i32) {
        let _ = self.define_and_report_duplicates(k1, k2, value);
    }

    /// Build the `4 * cnt` open-addressed `APHash` lookup table if not already
    /// populated (`do_integer_idict_create_hash` in
    /// `utils/private/utils_idict.f90:313-346`, `integer_idict_create_hash` in
    /// `utils/public/utils_lib.f90:772-777`).
    ///
    /// # Errors
    /// Returns `Err` if the dictionary is empty (`ierr = -1` when
    /// `.not. associated(idict)`) or hash construction fails.
    pub fn create_hash(&mut self) -> Result<usize, String> {
        self.inner.create_hash()
    }

    /// Look up the integer value associated with `(k1, k2)`
    /// (`find_key1_key2_entry` in `utils/private/utils_idict.f90:99-141`).
    #[must_use]
    pub fn lookup(&self, k1: i32, k2: i32) -> Option<i32> {
        self.inner.lookup(k1, k2)
    }

    /// Return the number of entries in the dictionary
    /// (`size_integer_idict` in `utils/private/utils_idict.f90:436-450`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Return `true` if the dictionary contains no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Return all `(k1, k2, value)` entries in upstream descending tree-walk
    /// order (`do_get_idict_entries` in `utils/private/utils_idict.f90:55-80`,
    /// `get_idict_entries` in `utils/public/utils_lib.f90:812-817`, #1109).
    #[must_use]
    pub fn entries(&self) -> Vec<(i32, i32, i32)> {
        let mut out = Vec::with_capacity(self.len());
        let _ = do_integer_idict_map(&self.inner, &mut |k1, k2, v| {
            out.push((k1, k2, v));
            0
        });
        out
    }
}
