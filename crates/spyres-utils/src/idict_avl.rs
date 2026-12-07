// SPDX-License-Identifier: GPL-3.0-or-later
//! Verbatim integer-pair `(key1, key2)` AVL tree + `APHash` dictionary port
//! (`utils/private/utils_idict.f90`).

use std::cmp::Ordering;

/// One node of [`AvlIntegerIdict`] (`type (integer_idict)` in
/// `utils/public/utils_def.f90:50-56`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdictNode {
    /// Primary integer key (`utils/public/utils_def.f90:51`).
    pub key1: i32,
    /// Secondary integer key (`utils/public/utils_def.f90:51`).
    pub key2: i32,
    /// Associated integer value (`utils/public/utils_def.f90:51`).
    pub value: i32,
    /// AVL subtree height (`1` at leaf).
    pub height: i32,
    /// Left child index (`(child.key1, child.key2) > (self.key1, self.key2)`).
    pub left: Option<usize>,
    /// Right child index (`(child.key1, child.key2) < (self.key1, self.key2)`).
    pub right: Option<usize>,
}

#[inline]
fn cmp_pair(a1: i32, a2: i32, b1: i32, b2: i32) -> Ordering {
    a1.cmp(&b1).then_with(|| a2.cmp(&b2))
}

/// Arena-backed AVL tree + `APHash` linear-probing dictionary for `(key1, key2)`
/// integer pairs (`utils/private/utils_idict.f90`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AvlIntegerIdict {
    /// Arena of allocated tree nodes.
    pub nodes: Vec<IdictNode>,
    /// Optional root node index (`None` when empty).
    pub root: Option<usize>,
    /// Optional open-addressed hash index slots into `nodes`.
    pub hash: Vec<Option<usize>>,
}

impl AvlIntegerIdict {
    /// Construct an empty [`AvlIntegerIdict`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            root: None,
            hash: Vec::new(),
        }
    }

    /// Define `(key1, key2) -> value`, returning `true` if already present
    /// (`do_integer_idict_define` in `utils/private/utils_idict.f90:275-312`).
    pub fn define(&mut self, key1: i32, key2: i32, value: i32) -> bool {
        self.hash.clear();
        let node = IdictNode {
            key1,
            key2,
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
    /// (`do_integer_idict_create_hash` in
    /// `utils/private/utils_idict.f90:315-346`).
    ///
    /// # Errors
    /// Returns `Err` if the dictionary is empty (`ierr = -1` when
    /// `.not. associated(idict)`), hash slot insertion overflows, or hash
    /// computation fails.
    pub fn create_hash(&mut self) -> Result<usize, String> {
        if !self.hash.is_empty() {
            return Ok(0);
        }
        let count = self.len();
        if self.root.is_none() || count == 0 {
            self.hash.clear();
            return Err("cannot create hash for empty integer_idict".to_owned());
        }
        let hash_size = 4 * count;
        let mut table = vec![None; hash_size];
        let mut collisions = 0_usize;
        do_enter_hash(&self.nodes, self.root, &mut table, &mut collisions)?;
        self.hash = table;
        Ok(collisions)
    }

    /// Look up `(key1, key2)` returning its value if present.
    #[must_use]
    pub fn lookup(&self, key1: i32, key2: i32) -> Option<i32> {
        find_key1_key2_entry(self, key1, key2).map(|idx| self.nodes[idx].value)
    }

    /// Return the number of unique entries stored.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Return `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

/// In-order (`left -> node -> right`) traversal of `idict`, halting early if
/// `fcn` returns non-zero
/// (`do_integer_idict_map` in `utils/private/utils_idict.f90:28-52`).
pub fn do_integer_idict_map<F>(idict: &AvlIntegerIdict, fcn: &mut F) -> i32
where
    F: FnMut(i32, i32, i32) -> i32,
{
    fn walk<F: FnMut(i32, i32, i32) -> i32>(
        nodes: &[IdictNode],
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
            let ierr = fcn(node.key1, node.key2, node.value);
            if ierr != 0 {
                return ierr;
            }
            let Some(next) = node.right else {
                return 0;
            };
            idx = next;
        }
    }

    walk(&idict.nodes, idict.root, fcn)
}

/// Find node index for `(key1, key2)` via hash table if present, else via
/// AVL tree search
/// (`find_key1_key2_entry` in `utils/private/utils_idict.f90:99-141`).
#[must_use]
pub fn find_key1_key2_entry(
    idict: &AvlIntegerIdict,
    key1: i32,
    key2: i32,
) -> Option<usize> {
    let root = idict.root?;
    if !idict.hash.is_empty() {
        let hash_size = idict.hash.len();
        let Ok(mut hashkey) = idict_hashkey(key1, key2, hash_size) else {
            return None;
        };
        for _ in 0..hash_size {
            let slot = idict.hash[hashkey - 1]?;
            let node = &idict.nodes[slot];
            if node.key1 == key1 && node.key2 == key2 {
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
        let node = &idict.nodes[idx];
        match cmp_pair(node.key1, node.key2, key1, key2) {
            Ordering::Equal => return Some(idx),
            Ordering::Less => idx = node.left?,
            Ordering::Greater => idx = node.right?,
        }
    }
}

/// Height of the left subtree of `nodes[n]`
/// (`insert_node::height_of_left_branch` in `utils/private/utils_idict.f90:206-213`).
#[must_use]
#[inline]
pub fn height_of_left_branch(nodes: &[IdictNode], n: usize) -> i32 {
    match nodes[n].left {
        None => 0,
        Some(left) => nodes[left].height,
    }
}

/// Height of the right subtree of `nodes[n]`
/// (`insert_node::height_of_right_branch` in `utils/private/utils_idict.f90:216-223`).
#[must_use]
#[inline]
pub fn height_of_right_branch(nodes: &[IdictNode], n: usize) -> i32 {
    match nodes[n].right {
        None => 0,
        Some(right) => nodes[right].height,
    }
}

/// AVL single right rotation lifting `k2.left`
/// (`insert_node::single_rotate_with_left` in
/// `utils/private/utils_idict.f90:226-239`).
pub fn single_rotate_with_left(nodes: &mut [IdictNode], k2: &mut usize) {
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
/// `utils/private/utils_idict.f90:242-255`).
pub fn single_rotate_with_right(nodes: &mut [IdictNode], k1: &mut usize) {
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
/// `utils/private/utils_idict.f90:258-262`).
pub fn double_rotate_with_left(nodes: &mut [IdictNode], k: &mut usize) {
    if let Some(mut left) = nodes[*k].left {
        single_rotate_with_right(nodes, &mut left);
        nodes[*k].left = Some(left);
    }
    single_rotate_with_left(nodes, k);
}

/// AVL right-left double rotation (`insert_node::double_rotate_with_right` in
/// `utils/private/utils_idict.f90:265-269`).
pub fn double_rotate_with_right(nodes: &mut [IdictNode], k: &mut usize) {
    if let Some(mut right) = nodes[*k].right {
        single_rotate_with_left(nodes, &mut right);
        nodes[*k].right = Some(right);
    }
    single_rotate_with_right(nodes, k);
}

/// Recursive AVL insertion on `(key1, key2)` pairs with rebalancing
/// (`insert_node` in `utils/private/utils_idict.f90:144-272`).
pub fn insert_node(
    nodes: &mut [IdictNode],
    node_idx: usize,
    root: &mut usize,
    duplicate: &mut bool,
) {
    let k1 = nodes[node_idx].key1;
    let k2 = nodes[node_idx].key2;
    let cmp = cmp_pair(k1, k2, nodes[*root].key1, nodes[*root].key2);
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
                cmp_pair(k1, k2, nodes[left].key1, nodes[left].key2)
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
                cmp_pair(nodes[right].key1, nodes[right].key2, k1, k2)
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

/// Insert every node in the integer-pair AVL tree rooted at `root` into
/// linear-probing hash table `hash`
/// (`do_enter_hash` in `utils/private/utils_idict.f90:453-487`).
///
/// # Errors
/// Returns `Err` if `hash` is full or [`idict_hashkey`] fails.
pub fn do_enter_hash(
    nodes: &[IdictNode],
    root: Option<usize>,
    hash: &mut [Option<usize>],
    collisions: &mut usize,
) -> Result<(), String> {
    let Some(mut idx) = root else {
        return Ok(());
    };
    let hash_size = hash.len();
    loop {
        let mut hashkey =
            idict_hashkey(nodes[idx].key1, nodes[idx].key2, hash_size)?;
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

#[inline]
fn aphash_step(hash: i32, c: i32) -> i32 {
    let new = if (c & 1) == 1 {
        (hash << 7) ^ c.wrapping_mul(hash << 3)
    } else {
        let shifted = i32::from_ne_bytes(
            (u32::from_ne_bytes(hash.to_ne_bytes()) >> 5).to_ne_bytes(),
        );
        !((hash << 11).wrapping_add(c ^ shifted))
    };
    hash ^ new
}

/// 1-based `APHash` slot index in `1..=hash_size` matching `idict_hashkey`
/// (`utils/private/utils_idict.f90:490-523`).
///
/// # Errors
/// Returns `Err` if `hash_size == 0` or if 32-bit signed negation produces a
/// non-positive slot index (`<= 0`).
pub fn idict_hashkey(
    key1: i32,
    key2: i32,
    hash_size: usize,
) -> Result<usize, String> {
    if hash_size == 0 {
        return Err("idict_hashkey requires hash_size > 0".to_owned());
    }
    let mut hash: i32 = i32::from_ne_bytes(0xAAAA_AAAA_u32.to_ne_bytes());
    hash = aphash_step(hash, key1);
    let raw = aphash_step(hash, key2);
    let pos = match raw.cmp(&0) {
        Ordering::Less => raw.wrapping_neg(),
        Ordering::Equal => 1,
        Ordering::Greater => raw,
    };
    if pos <= 0 {
        return Err(format!("bad idict_hashkey for ({key1}, {key2})"));
    }
    let pos_usize = usize::try_from(pos)
        .map_err(|_| format!("bad idict_hashkey for ({key1}, {key2})"))?;
    Ok(1 + ((pos_usize - 1) % hash_size))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_avl_idict_insert_balance_hash_and_map() {
        let mut empty = AvlIntegerIdict::new();
        assert!(empty.create_hash().is_err());

        let mut idict = AvlIntegerIdict::new();
        for (idx, (k1, k2)) in
            [(1, 1), (1, 4), (2, 1), (2, 2), (6, 12), (7, 14), (8, 16)]
                .into_iter()
                .enumerate()
        {
            assert!(!idict.define(
                k1,
                k2,
                i32::try_from(idx + 1).expect("fits i32")
            ));
        }
        assert!(idict.define(2, 2, 42));
        assert_eq!(idict.len(), 7);
        assert_eq!(idict.lookup(2, 2), Some(42));
        assert_eq!(idict.lookup(9, 9), None);

        let mut visited = Vec::new();
        let ierr = do_integer_idict_map(&idict, &mut |k1, k2, v| {
            visited.push((k1, k2, v));
            0
        });
        assert_eq!(ierr, 0);
        // Descending order because larger pairs go left.
        assert_eq!(
            visited,
            vec![
                (8, 16, 7),
                (7, 14, 6),
                (6, 12, 5),
                (2, 2, 42),
                (2, 1, 3),
                (1, 4, 2),
                (1, 1, 1),
            ]
        );

        let _collisions = idict.create_hash().expect("hash table builds");
        assert_eq!(idict.lookup(2, 2), Some(42));
        assert_eq!(idict.lookup(8, 16), Some(7));
        assert_eq!(idict.lookup(0, 0), None);
    }
}
