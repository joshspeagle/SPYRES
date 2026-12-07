// SPDX-License-Identifier: GPL-3.0-or-later
//! Verbatim AVL tree + `APHash` dictionary port (`utils/private/utils_dict.f90`).
//!
//! Preserves MESA's exact `LGT` left-branch AVL insertion order (descending
//! key traversal in [`do_integer_dict_map`]), 50-byte blank-padded key
//! semantics, and `APHash` linear-probing table ([`dict_hashkey`],
//! [`do_enter_hash`], [`find_key_entry`]).

use std::cmp::Ordering;

use crate::dict::MAXLEN_KEY_STRING;

#[inline]
fn trim_end_spaces(s: &str) -> &str {
    s.trim_end_matches(' ')
}

#[inline]
fn stored_key(key: &str) -> String {
    let bytes = key.as_bytes();
    let cut = &bytes[..bytes.len().min(MAXLEN_KEY_STRING)];
    String::from_utf8_lossy(cut)
        .trim_end_matches(' ')
        .to_owned()
}

/// Fortran fixed-width / character comparison (`LGT`/`LLT`/`==`) padding the
/// shorter slice with ASCII spaces (`0x20`).
#[inline]
fn fortran_cmp_str(a: &str, b: &str) -> Ordering {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let n = ab.len().max(bb.len());
    for i in 0..n {
        let ca = ab.get(i).copied().unwrap_or(b' ');
        let cb = bb.get(i).copied().unwrap_or(b' ');
        match ca.cmp(&cb) {
            Ordering::Equal => {}
            ord => return ord,
        }
    }
    Ordering::Equal
}

#[inline]
fn fortran_eq_str(a: &str, b: &str) -> bool {
    fortran_cmp_str(a, b) == Ordering::Equal
}

/// One node of [`AvlIntegerDict`] (`type (integer_dict)` in
/// `utils/public/utils_def.f90:36-43`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DictNode {
    /// Blank-trimmed key up to `50` bytes (`maxlen_key_string`).
    pub key: String,
    /// Associated integer value.
    pub value: i64,
    /// AVL subtree height (`1` at leaf).
    pub height: i32,
    /// Left child index (`LGT(child.key, self.key)`).
    pub left: Option<usize>,
    /// Right child index (`LLT(child.key, self.key)`).
    pub right: Option<usize>,
}

/// Arena-backed AVL tree + `APHash` linear-probing dictionary matching
/// `utils/private/utils_dict.f90`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AvlIntegerDict {
    /// Arena of allocated tree nodes.
    pub nodes: Vec<DictNode>,
    /// Optional root node index (`None` when empty).
    pub root: Option<usize>,
    /// Optional open-addressed hash index slots into `nodes`.
    pub hash: Vec<Option<usize>>,
}

impl AvlIntegerDict {
    /// Construct an empty [`AvlIntegerDict`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            root: None,
            hash: Vec::new(),
        }
    }

    /// Define `key -> value`, returning `true` if `key` already existed
    /// (`do_integer_dict_define` in `utils/private/utils_dict.f90:273-310`).
    pub fn define(&mut self, key: &str, value: i64) -> bool {
        self.hash.clear();
        let node = DictNode {
            key: stored_key(key),
            value,
            height: 1,
            left: None,
            right: None,
        };
        let Some(mut root_idx) = self.root else {
            self.nodes.push(node);
            self.root = Some(self.nodes.len() - 1);
            return false;
        };
        let node_idx = self.nodes.len();
        self.nodes.push(node);
        let mut duplicate = false;
        insert_node(&mut self.nodes, node_idx, &mut root_idx, &mut duplicate);
        self.root = Some(root_idx);
        if duplicate {
            self.nodes.pop();
        }
        duplicate
    }

    /// Build the `APHash` linear-probing table over all current tree nodes
    /// (`do_integer_dict_create_hash` in
    /// `utils/private/utils_dict.f90:313-346`).
    ///
    /// # Errors
    /// Returns `Err` if the dictionary is empty (`ierr = -1` when
    /// `.not. associated(dict)`), hash slot insertion overflows, or hash
    /// computation fails.
    pub fn create_hash(&mut self) -> Result<usize, String> {
        if !self.hash.is_empty() {
            return Ok(0);
        }
        let count = self.len();
        if self.root.is_none() || count == 0 {
            self.hash.clear();
            return Err("cannot create hash for empty integer_dict".to_owned());
        }
        let hash_size = 4 * count;
        let mut table = vec![None; hash_size];
        let mut collisions = 0_usize;
        do_enter_hash(&self.nodes, self.root, &mut table, &mut collisions)?;
        self.hash = table;
        Ok(collisions)
    }

    /// Look up `key`, returning its associated integer value if present.
    #[must_use]
    pub fn lookup(&self, key: &str) -> Option<i64> {
        find_key_entry(self, key).map(|idx| self.nodes[idx].value)
    }

    /// Return the number of unique entries currently stored in the tree.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Return `true` when the dictionary has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

/// In-order (`left -> node -> right`) traversal of `dict`, halting early if
/// `fcn` returns a non-zero error code
/// (`do_integer_dict_map` in `utils/private/utils_dict.f90:28-53`).
pub fn do_integer_dict_map<F>(dict: &AvlIntegerDict, fcn: &mut F) -> i32
where
    F: FnMut(&str, i64) -> i32,
{
    fn walk<F: FnMut(&str, i64) -> i32>(
        nodes: &[DictNode],
        start: Option<usize>,
        fcn: &mut F,
    ) -> i32 {
        let Some(mut idx) = start else {
            return 0;
        };
        loop {
            let node = &nodes[idx];
            if node.left.is_some() {
                let ierr = walk(nodes, node.left, fcn);
                if ierr != 0 {
                    return ierr;
                }
            }
            let ierr = fcn(&node.key, node.value);
            if ierr != 0 {
                return ierr;
            }
            let Some(next) = node.right else {
                return 0;
            };
            idx = next;
        }
    }

    walk(&dict.nodes, dict.root, fcn)
}

/// Find the node index for `key` via `APHash` open addressing if hashed, else by
/// descending the AVL tree
/// (`find_key_entry` in `utils/private/utils_dict.f90:101-141`).
#[must_use]
pub fn find_key_entry(dict: &AvlIntegerDict, key: &str) -> Option<usize> {
    let root = dict.root?;
    if !dict.hash.is_empty() {
        let hash_size = dict.hash.len();
        let Ok(mut hashkey) = dict_hashkey(key, hash_size) else {
            return None;
        };
        for _ in 0..hash_size {
            let slot = dict.hash[hashkey - 1]?;
            if fortran_eq_str(&dict.nodes[slot].key, key) {
                return Some(slot);
            }
            hashkey += 1;
            if hashkey > hash_size {
                hashkey = 1;
            }
        }
        return None;
    }

    let mut idx = root;
    loop {
        let node = &dict.nodes[idx];
        match fortran_cmp_str(&node.key, key) {
            Ordering::Equal => return Some(idx),
            Ordering::Less => idx = node.left?,
            Ordering::Greater => idx = node.right?,
        }
    }
}

/// Height of the left subtree of `nodes[n]`
/// (`insert_node::height_of_left_branch` in `utils/private/utils_dict.f90:204-211`).
#[must_use]
#[inline]
pub fn height_of_left_branch(nodes: &[DictNode], n: usize) -> i32 {
    match nodes[n].left {
        None => 0,
        Some(left) => nodes[left].height,
    }
}

/// Height of the right subtree of `nodes[n]`
/// (`insert_node::height_of_right_branch` in `utils/private/utils_dict.f90:214-221`).
#[must_use]
#[inline]
pub fn height_of_right_branch(nodes: &[DictNode], n: usize) -> i32 {
    match nodes[n].right {
        None => 0,
        Some(right) => nodes[right].height,
    }
}

/// AVL single right rotation lifting `k2.left`
/// (`insert_node::single_rotate_with_left` in
/// `utils/private/utils_dict.f90:224-237`).
pub fn single_rotate_with_left(nodes: &mut [DictNode], k2: &mut usize) {
    let Some(k1) = nodes[*k2].left else {
        return;
    };
    nodes[*k2].left = nodes[k1].right;
    nodes[k1].right = Some(*k2);
    nodes[*k2].height = height_of_left_branch(nodes, *k2)
        .max(height_of_right_branch(nodes, *k2))
        + 1;
    nodes[k1].height =
        height_of_left_branch(nodes, k1).max(nodes[*k2].height) + 1;
    *k2 = k1;
}

/// AVL single left rotation lifting `k1.right`
/// (`insert_node::single_rotate_with_right` in
/// `utils/private/utils_dict.f90:240-253`).
pub fn single_rotate_with_right(nodes: &mut [DictNode], k1: &mut usize) {
    let Some(k2) = nodes[*k1].right else {
        return;
    };
    nodes[*k1].right = nodes[k2].left;
    nodes[k2].left = Some(*k1);
    nodes[*k1].height = height_of_right_branch(nodes, *k1)
        .max(height_of_left_branch(nodes, *k1))
        + 1;
    nodes[k2].height =
        height_of_right_branch(nodes, k2).max(nodes[*k1].height) + 1;
    *k1 = k2;
}

/// AVL left-right double rotation (`insert_node::double_rotate_with_left` in
/// `utils/private/utils_dict.f90:256-260`).
pub fn double_rotate_with_left(nodes: &mut [DictNode], k: &mut usize) {
    if let Some(mut left) = nodes[*k].left {
        single_rotate_with_right(nodes, &mut left);
        nodes[*k].left = Some(left);
    }
    single_rotate_with_left(nodes, k);
}

/// AVL right-left double rotation (`insert_node::double_rotate_with_right` in
/// `utils/private/utils_dict.f90:263-267`).
pub fn double_rotate_with_right(nodes: &mut [DictNode], k: &mut usize) {
    if let Some(mut right) = nodes[*k].right {
        single_rotate_with_left(nodes, &mut right);
        nodes[*k].right = Some(right);
    }
    single_rotate_with_right(nodes, k);
}

/// Recursive AVL insertion with `LGT` left ordering and rebalancing
/// (`insert_node` in `utils/private/utils_dict.f90:144-270`).
pub fn insert_node(
    nodes: &mut [DictNode],
    node_idx: usize,
    root: &mut usize,
    duplicate: &mut bool,
) {
    let node_key = nodes[node_idx].key.clone();
    let cmp = fortran_cmp_str(&node_key, &nodes[*root].key);
    if cmp == Ordering::Equal {
        nodes[*root].value = nodes[node_idx].value;
        *duplicate = true;
        return;
    }

    if cmp == Ordering::Greater {
        if let Some(mut left) = nodes[*root].left {
            insert_node(nodes, node_idx, &mut left, duplicate);
            nodes[*root].left = Some(left);
        } else {
            nodes[*root].left = Some(node_idx);
        }
        let height_left =
            nodes[*root].left.map_or(0, |left| nodes[left].height);
        let height_right = height_of_right_branch(nodes, *root);
        if height_left - height_right == 2 {
            let left_gt = nodes[*root].left.is_some_and(|left| {
                fortran_cmp_str(&node_key, &nodes[left].key)
                    == Ordering::Greater
            });
            if left_gt {
                single_rotate_with_left(nodes, root);
            } else {
                double_rotate_with_left(nodes, root);
            }
        }
    } else {
        if let Some(mut right) = nodes[*root].right {
            insert_node(nodes, node_idx, &mut right, duplicate);
            nodes[*root].right = Some(right);
        } else {
            nodes[*root].right = Some(node_idx);
        }
        let height_right =
            nodes[*root].right.map_or(0, |right| nodes[right].height);
        let height_left = height_of_left_branch(nodes, *root);
        if height_right - height_left == 2 {
            let right_gt = nodes[*root].right.is_some_and(|right| {
                fortran_cmp_str(&nodes[right].key, &node_key)
                    == Ordering::Greater
            });
            if right_gt {
                single_rotate_with_right(nodes, root);
            } else {
                double_rotate_with_right(nodes, root);
            }
        }
    }

    let height_right = height_of_right_branch(nodes, *root);
    let height_left = height_of_left_branch(nodes, *root);
    nodes[*root].height = height_right.max(height_left) + 1;
}

/// Insert every node in the AVL tree rooted at `root` into linear-probing
/// hash table `hash` (`do_enter_hash` in `utils/private/utils_dict.f90:450-484`).
///
/// # Errors
/// Returns `Err` if `hash` is full (`not okay`) or [`dict_hashkey`] fails.
pub fn do_enter_hash(
    nodes: &[DictNode],
    root: Option<usize>,
    hash: &mut [Option<usize>],
    collisions: &mut usize,
) -> Result<(), String> {
    let Some(mut idx) = root else {
        return Ok(());
    };
    let hash_size = hash.len();
    loop {
        let mut hashkey = dict_hashkey(&nodes[idx].key, hash_size)?;
        let mut okay = false;
        for _ in 0..hash_size {
            if hash[hashkey - 1].is_none() {
                hash[hashkey - 1] = Some(idx);
                okay = true;
                break;
            }
            hashkey += 1;
            *collisions += 1;
            if hashkey > hash_size {
                hashkey = 1;
            }
        }
        if !okay {
            return Err("failed in do_enter_hash".to_owned());
        }
        if nodes[idx].left.is_some() {
            do_enter_hash(nodes, nodes[idx].left, hash, collisions)?;
        }
        let Some(next) = nodes[idx].right else {
            return Ok(());
        };
        idx = next;
    }
}

/// 1-based `APHash` slot index in `1..=hash_size` matching `dict_hashkey`
/// (`utils/private/utils_dict.f90:487-520`).
///
/// # Errors
/// Returns `Err` if `hash_size == 0` or if 32-bit signed negation of
/// `i32::MIN` yields a non-positive hash (`<= 0`).
pub fn dict_hashkey(key: &str, hash_size: usize) -> Result<usize, String> {
    if hash_size == 0 {
        return Err("dict_hashkey requires hash_size > 0".to_owned());
    }
    let trimmed = trim_end_spaces(key).as_bytes();
    if trimmed.is_empty() {
        return Ok(1);
    }
    let mut hash: i32 = i32::from_ne_bytes(0xAAAA_AAAA_u32.to_ne_bytes());
    for &b in trimmed {
        let c = i32::from(b);
        let new = if (c & 1) == 1 {
            (hash << 7) ^ c.wrapping_mul(hash << 3)
        } else {
            let shifted = i32::from_ne_bytes(
                (u32::from_ne_bytes(hash.to_ne_bytes()) >> 5).to_ne_bytes(),
            );
            !((hash << 11).wrapping_add(c ^ shifted))
        };
        hash ^= new;
    }
    let pos = match hash.cmp(&0) {
        Ordering::Less => hash.wrapping_neg(),
        Ordering::Equal => 1,
        Ordering::Greater => hash,
    };
    if pos <= 0 {
        return Err(format!("bad dict_hashkey for {}", trim_end_spaces(key)));
    }
    let pos_usize = usize::try_from(pos).map_err(|_| {
        format!("bad dict_hashkey for {}", trim_end_spaces(key))
    })?;
    Ok(1 + ((pos_usize - 1) % hash_size))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_avl_dict_insert_balance_hash_and_map() {
        let mut empty = AvlIntegerDict::new();
        assert!(empty.create_hash().is_err());

        let mut dict = AvlIntegerDict::new();
        for (i, key) in ["h1", "he3", "he4", "c12", "n14", "o16", "fe56"]
            .into_iter()
            .enumerate()
        {
            assert!(!dict.define(key, i64::try_from(i + 1).expect("fits i64")));
        }
        assert!(dict.define("he4  ", 99));
        assert_eq!(dict.len(), 7);
        assert_eq!(dict.lookup("he4"), Some(99));
        assert_eq!(dict.lookup("missing"), None);

        let mut visited = Vec::new();
        let ierr = do_integer_dict_map(&dict, &mut |k, v| {
            visited.push((k.to_owned(), v));
            0
        });
        assert_eq!(ierr, 0);
        // Descending order because larger keys go left.
        assert_eq!(
            visited.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(),
            ["o16", "n14", "he4", "he3", "h1", "fe56", "c12"]
        );

        let _collisions = dict.create_hash().expect("hash table builds");
        assert_eq!(dict.lookup("he4"), Some(99));
        assert_eq!(dict.lookup("fe56"), Some(7));
        assert_eq!(dict.lookup("absent"), None);
    }
}
