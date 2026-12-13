const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Node {
    parent: u32,
    base: u32,
    token: u32,
}
const EMPTY: Node = Node {
    parent: NONE,
    base: NONE,
    token: NONE,
};

// Pack each sibling group at base + byte. The parent check rejects collisions
// on missing edges. Reserve all 256 possible probes even for the last group.
pub(crate) fn build(vocab: &[&[u8]]) -> Result<Vec<Node>, String> {
    let mut keys: Vec<_> = vocab
        .iter()
        .enumerate()
        .filter(|(_, b)| !b.is_empty())
        .map(|(id, b)| (b.iter().rev().copied().collect::<Vec<_>>(), id as u32))
        .collect();
    keys.sort_unstable();
    keys.dedup_by(|a, b| a.0 == b.0);
    let mut nodes = vec![Node { parent: 0, ..EMPTY }];
    let mut pending = vec![(0usize, 0usize, keys.as_slice())];
    let mut first_free = 1;
    while let Some((parent, depth, mut range)) = pending.pop() {
        if let Some((key, id)) = range.first()
            && key.len() == depth
        {
            nodes[parent].token = *id;
            range = &range[1..];
        }
        if range.is_empty() {
            continue;
        }
        let groups = range
            .chunk_by(|a, b| a.0[depth] == b.0[depth])
            .collect::<Vec<_>>();
        while first_free < nodes.len() && nodes[first_free].parent != NONE {
            first_free += 1;
        }
        // Slot zero is the root, never an edge, even for a missing NUL.
        let mut base = first_free.saturating_sub(range[0].0[depth] as usize).max(1);
        while groups.iter().any(|g| {
            nodes
                .get(base + g[0].0[depth] as usize)
                .is_some_and(|v| v.parent != NONE)
        }) {
            base += 1;
        }
        if base + 256 >= NONE as usize {
            return Err("CUDA trie exceeds u32 address space".into());
        }
        nodes.resize(nodes.len().max(base + 256), EMPTY);
        nodes[parent].base = base as u32;
        for g in groups {
            let pos = base + g[0].0[depth] as usize;
            nodes[pos].parent = parent as u32;
            pending.push((pos, depth + 1, g));
        }
    }
    Ok(nodes)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn absent_nul_cannot_loop_to_root() {
        let nodes = build(&[b"a"]).unwrap();
        assert_ne!(nodes[nodes[0].base as usize].parent, 0);
    }

    #[test]
    fn reverse_trie_keeps_smallest_id_and_checks_parent() {
        let nodes = build(&[b"", b"a", b"ba", b"ba", b"\xff\0", b"ca"]).unwrap();
        let lookup = |key: &[u8]| {
            let mut p = 0;
            for b in key.iter().rev() {
                if nodes[p].base == NONE {
                    return NONE;
                }
                let j = nodes[p].base as usize + *b as usize;
                if nodes[j].parent != p as u32 {
                    return NONE;
                }
                p = j;
            }
            nodes[p].token
        };
        for (k, id) in [
            (b"a".as_slice(), 1),
            (b"ba", 2),
            (b"\xff\0", 4),
            (b"ca", 5),
            (b"", NONE),
            (b"aa", NONE),
            (b"b", NONE),
        ] {
            assert_eq!(lookup(k), id);
        }
    }
}
