// LCS variants for ROUGE-L: the function boundary, the algorithm and SIMD, measured separately.
//
// Bit-parallel LCS (Allison–Dix / Crochemore et al. 2001): bits run over `can` positions, one row per
// `ref` token. V starts all ones; for each ref token x, U = V & M[x], V = (V + U) | (V & !U).
// The DP cell T[i][j] equals the number of zero bits of V_i among positions 0..j, so keeping every
// row lets the backtrack ask the same questions as rouge_score's `_backtrack_norec`, with the same
// tie-breaking.
use pyo3::prelude::*;
use std::collections::HashMap;

/// Map both token lists to small integer ids, exact string equality.
fn intern<'a>(a: &'a [String], b: &'a [String]) -> (Vec<u32>, Vec<u32>, usize) {
    let mut ids: HashMap<&'a str, u32> = HashMap::with_capacity(a.len() + b.len());
    let mut get = |s: &'a str| -> u32 {
        let n = ids.len() as u32;
        *ids.entry(s).or_insert(n)
    };
    let ia: Vec<u32> = a.iter().map(|s| get(s)).collect();
    let ib: Vec<u32> = b.iter().map(|s| get(s)).collect();
    let n = ids.len();
    (ia, ib, n)
}

/// Match masks over the positions of `bits` (words of 64), one per token id.
fn masks(bits: &[u32], vocab: usize, words: usize) -> Vec<u64> {
    let mut m = vec![0u64; vocab * words];
    for (j, &t) in bits.iter().enumerate() {
        m[t as usize * words + j / 64] |= 1u64 << (j % 64);
    }
    m
}

/// One row step, multiword: V = (V + U) | (V & !U), U = V & M.
#[inline]
fn step(v: &mut [u64], mrow: &[u64]) {
    let mut carry = 0u64;
    for w in 0..v.len() {
        let u = v[w] & mrow[w];
        let (s1, c1) = v[w].overflowing_add(u);
        let (s2, c2) = s1.overflowing_add(carry);
        carry = (c1 | c2) as u64;
        v[w] = s2 | (v[w] & !u);
    }
}

fn zeros_in(v: &[u64], len: usize) -> usize {
    let mut ones = 0usize;
    let full = len / 64;
    for w in &v[..full] {
        ones += w.count_ones() as usize;
    }
    if len % 64 != 0 {
        ones += (v[full] & ((1u64 << (len % 64)) - 1)).count_ones() as usize;
    }
    len - ones
}

fn lcs_len_bits(ia: &[u32], ib: &[u32], vocab: usize) -> usize {
    // bits over the shorter sequence: fewer words per step; LCS length is symmetric.
    let (rows, bits) = if ib.len() <= ia.len() { (ia, ib) } else { (ib, ia) };
    if bits.is_empty() {
        return 0;
    }
    let words = bits.len().div_ceil(64);
    let m = masks(bits, vocab, words);
    let mut v = vec![u64::MAX; words];
    for &x in rows {
        step(&mut v, &m[x as usize * words..(x as usize + 1) * words]);
    }
    zeros_in(&v, bits.len())
}

// ---------------- the boundary RiT uses today ----------------

/// `_lcs_table` as RiT's literal Rust does it: the full table goes back to Python.
#[pyfunction]
pub fn lcs_table_list(r#ref: Vec<String>, can: Vec<String>) -> Vec<Vec<u32>> {
    let (n, m) = (r#ref.len(), can.len());
    let mut t = vec![vec![0u32; m + 1]; n + 1];
    for i in 1..=n {
        for j in 1..=m {
            t[i][j] = if r#ref[i - 1] == can[j - 1] { t[i - 1][j - 1] + 1 } else { t[i - 1][j].max(t[i][j - 1]) };
        }
    }
    t
}

// ---------------- LCS length only (what rougeL needs) ----------------

/// Table DP, two rows, string comparisons.
#[pyfunction]
pub fn lcs_len_dp(r#ref: Vec<String>, can: Vec<String>) -> usize {
    let m = can.len();
    let mut prev = vec![0u32; m + 1];
    let mut cur = vec![0u32; m + 1];
    for a in &r#ref {
        for j in 1..=m {
            cur[j] = if *a == can[j - 1] { prev[j - 1] + 1 } else { prev[j].max(cur[j - 1]) };
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[m] as usize
}

/// Bit-parallel, after interning the tokens.
#[pyfunction]
pub fn lcs_len_bits_py(r#ref: Vec<String>, can: Vec<String>) -> usize {
    let (ia, ib, vocab) = intern(&r#ref, &can);
    lcs_len_bits(&ia, &ib, vocab)
}

/// Bit-parallel over many pairs in one call (amortizes the Python→Rust call).
#[pyfunction]
pub fn lcs_len_bits_batch(pairs: Vec<(Vec<String>, Vec<String>)>) -> Vec<usize> {
    pairs
        .iter()
        .map(|(a, b)| {
            let (ia, ib, vocab) = intern(a, b);
            lcs_len_bits(&ia, &ib, vocab)
        })
        .collect()
}

/// Same, two pairs per NEON vector when both fit in one 64-bit word; the rest scalar.
#[cfg(target_arch = "aarch64")]
#[pyfunction]
pub fn lcs_len_bits_batch_neon(pairs: Vec<(Vec<String>, Vec<String>)>) -> Vec<usize> {
    use std::arch::aarch64::*;
    // Prepare every pair: rows of single-word masks, or None for the multiword path.
    struct Prep {
        rows: Vec<u64>,
        bits_len: usize,
    }
    let mut out = vec![0usize; pairs.len()];
    let mut single: Vec<(usize, Prep)> = Vec::new();
    for (k, (a, b)) in pairs.iter().enumerate() {
        let (ia, ib, vocab) = intern(a, b);
        let (rows, bits) = if ib.len() <= ia.len() { (&ia, &ib) } else { (&ib, &ia) };
        if bits.is_empty() {
            continue;
        }
        if bits.len() > 64 {
            out[k] = lcs_len_bits(&ia, &ib, vocab);
            continue;
        }
        let m = masks(bits, vocab, 1);
        single.push((k, Prep { rows: rows.iter().map(|&x| m[x as usize]).collect(), bits_len: bits.len() }));
    }
    let mut it = single.chunks(2);
    for ch in &mut it {
        if ch.len() == 1 {
            let (k, p) = &ch[0];
            let mut v = [u64::MAX];
            for &mm in &p.rows {
                step(&mut v, &[mm]);
            }
            out[*k] = zeros_in(&v, p.bits_len);
            continue;
        }
        let (k0, p0) = &ch[0];
        let (k1, p1) = &ch[1];
        let steps = p0.rows.len().max(p1.rows.len());
        unsafe {
            let mut v = vdupq_n_u64(u64::MAX);
            for s in 0..steps {
                // a pair that has run out of rows gets a zero mask: U = 0 leaves V unchanged.
                let m0 = *p0.rows.get(s).unwrap_or(&0);
                let m1 = *p1.rows.get(s).unwrap_or(&0);
                let mm = vcombine_u64(vcreate_u64(m0), vcreate_u64(m1));
                let u = vandq_u64(v, mm);
                v = vorrq_u64(vaddq_u64(v, u), vbicq_u64(v, u));
            }
            let w0 = vgetq_lane_u64(v, 0);
            let w1 = vgetq_lane_u64(v, 1);
            out[*k0] = zeros_in(&[w0], p0.bits_len);
            out[*k1] = zeros_in(&[w1], p1.bits_len);
        }
    }
    out
}

// ---------------- LCS indices (what rougeLsum needs, via lcs_ind) ----------------

/// rouge_score's `lcs_ind`: DP table + `_backtrack_norec`, returning only the indices.
#[pyfunction]
pub fn lcs_ind_dp(r#ref: Vec<String>, can: Vec<String>) -> Vec<usize> {
    let (n, m) = (r#ref.len(), can.len());
    let w = m + 1;
    let mut t = vec![0u32; (n + 1) * w];
    for i in 1..=n {
        for j in 1..=m {
            t[i * w + j] = if r#ref[i - 1] == can[j - 1] {
                t[(i - 1) * w + j - 1] + 1
            } else {
                t[(i - 1) * w + j].max(t[i * w + j - 1])
            };
        }
    }
    let (mut i, mut j) = (n, m);
    let mut out = Vec::new();
    while i > 0 && j > 0 {
        if r#ref[i - 1] == can[j - 1] {
            out.push(i - 1);
            i -= 1;
            j -= 1;
        } else if t[i * w + j - 1] > t[(i - 1) * w + j] {
            j -= 1;
        } else {
            i -= 1;
        }
    }
    out.reverse();
    out
}

/// Bit-parallel rows kept for the backtrack; T[i][j] = zeros of V_i in bits 0..j.
#[pyfunction]
pub fn lcs_ind_bits(r#ref: Vec<String>, can: Vec<String>) -> Vec<usize> {
    let (n, m) = (r#ref.len(), can.len());
    if n == 0 || m == 0 {
        return Vec::new();
    }
    let (ia, ib, vocab) = intern(&r#ref, &can);
    let words = m.div_ceil(64);
    let mk = masks(&ib, vocab, words);
    let mut rows = vec![u64::MAX; (n + 1) * words];
    for i in 1..=n {
        let (prev, cur) = rows.split_at_mut(i * words);
        cur[..words].copy_from_slice(&prev[(i - 1) * words..]);
        let x = ia[i - 1] as usize;
        step(&mut cur[..words], &mk[x * words..(x + 1) * words]);
    }
    let t = |i: usize, j: usize| -> usize { zeros_in(&rows[i * words..(i + 1) * words], j) };
    let (mut i, mut j) = (n, m);
    let mut out = Vec::new();
    while i > 0 && j > 0 {
        if ia[i - 1] == ib[j - 1] {
            out.push(i - 1);
            i -= 1;
            j -= 1;
        } else if t(i, j - 1) > t(i - 1, j) {
            j -= 1;
        } else {
            i -= 1;
        }
    }
    out.reverse();
    out
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(lcs_table_list, m)?)?;
    m.add_function(wrap_pyfunction!(lcs_len_dp, m)?)?;
    m.add_function(wrap_pyfunction!(lcs_len_bits_py, m)?)?;
    m.add_function(wrap_pyfunction!(lcs_len_bits_batch, m)?)?;
    #[cfg(target_arch = "aarch64")]
    m.add_function(wrap_pyfunction!(lcs_len_bits_batch_neon, m)?)?;
    m.add_function(wrap_pyfunction!(lcs_ind_dp, m)?)?;
    m.add_function(wrap_pyfunction!(lcs_ind_bits, m)?)?;
    Ok(())
}
