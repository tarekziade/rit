use rit_runtime::*;
use std::collections::HashMap;

pub fn rit_impl(p_ref: Vec<String>, can: Vec<String>) -> RitResult<Vec<i64>> {
    let rows = p_ref.len();
    let cols = can.len();
    if rows == 0 || cols == 0 {
        return Ok(Vec::new());
    }

    // Intern strings to integer ids for fast equality checks.
    let mut map: HashMap<&str, u32> = HashMap::with_capacity(rows + cols);
    let mut next: u32 = 0;
    let mut rid: Vec<u32> = Vec::with_capacity(rows);
    for s in p_ref.iter() {
        let id = *map.entry(s.as_str()).or_insert_with(|| {
            let v = next;
            next += 1;
            v
        });
        rid.push(id);
    }
    let mut cid: Vec<u32> = Vec::with_capacity(cols);
    for s in can.iter() {
        let id = match map.get(s.as_str()) {
            Some(&v) => v,
            None => u32::MAX, // never matches anything in ref
        };
        cid.push(id);
    }

    let w = cols + 1;
    let mut t: Vec<u32> = vec![0u32; (rows + 1) * w];
    for i in 1..=rows {
        let ri = rid[i - 1];
        let (prev, cur) = t.split_at_mut(i * w);
        let prev = &prev[(i - 1) * w..];
        let cur = &mut cur[..w];
        for j in 1..=cols {
            if ri == cid[j - 1] {
                cur[j] = prev[j - 1] + 1;
            } else {
                let a = prev[j];
                let b = cur[j - 1];
                cur[j] = if b > a { b } else { a };
            }
        }
    }

    let mut i = rows;
    let mut j = cols;
    let mut out: Vec<i64> = Vec::new();
    while i > 0 && j > 0 {
        if rid[i - 1] == cid[j - 1] {
            out.push((i - 1) as i64);
            i -= 1;
            j -= 1;
        } else if t[i * w + j - 1] > t[(i - 1) * w + j] {
            j -= 1;
        } else {
            i -= 1;
        }
    }
    out.reverse();
    Ok(out)
}
