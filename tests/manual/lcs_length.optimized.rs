use rit_runtime::*;
use std::collections::HashMap;

// Bit-parallel LCS (Allison-Dix / Crochemore et al.): bits over b's positions, one step per token of a.
pub fn rit_impl(a: Vec<String>, b: Vec<String>) -> RitResult<i64> {
    if a.is_empty() || b.is_empty() {
        return Ok(0);
    }
    let words = b.len().div_ceil(64);
    let mut ids: HashMap<&str, usize> = HashMap::new();
    let mut masks: Vec<u64> = Vec::new();
    for (j, y) in b.iter().enumerate() {
        let n = ids.len();
        let id = *ids.entry(y.as_str()).or_insert(n);
        if id == n {
            masks.extend(std::iter::repeat(0u64).take(words));
        }
        masks[id * words + j / 64] |= 1u64 << (j % 64);
    }
    let zero = vec![0u64; words];
    let mut v = vec![u64::MAX; words];
    for x in &a {
        let m = match ids.get(x.as_str()) {
            Some(&id) => &masks[id * words..(id + 1) * words],
            None => &zero[..],
        };
        let mut carry = 0u64;
        for w in 0..words {
            let u = v[w] & m[w];
            let (s1, c1) = v[w].overflowing_add(u);
            let (s2, c2) = s1.overflowing_add(carry);
            carry = (c1 | c2) as u64;
            v[w] = s2 | (v[w] & !u);
        }
    }
    let mut ones = 0usize;
    for (w, word) in v.iter().enumerate() {
        let bits = if w + 1 == words && b.len() % 64 != 0 { b.len() % 64 } else { 64 };
        let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        ones += (word & mask).count_ones() as usize;
    }
    Ok((b.len() - ones) as i64)
}
