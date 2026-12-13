use rit_runtime::*;

pub fn rit_impl(ids: Vec<i64>, window: i64) -> RitResult<IndexMap<i64, i64>> {
    let mut table: IndexMap<i64, i64> = IndexMap::new();
    let n = ids.len();
    let n128 = n as i128;
    let w128 = window as i128;
    for i in 0..n {
        let upper = (i as i128) + w128 + 1;
        let end128 = if upper < n128 { upper } else { n128 };
        let start = i + 1;
        if end128 <= start as i128 {
            continue;
        }
        let end = end128 as usize;
        let mut a0 = ids[i];
        for &bj in &ids[start..end] {
            let mut a = a0;
            let mut b = bj;
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            let key = match a.checked_mul(100000).and_then(|x| x.checked_add(b)) {
                Some(k) => k,
                None => return Err(RitError::Fallback),
            };
            let e = table.entry(key).or_insert(0);
            *e = match e.checked_add(1) {
                Some(v) => v,
                None => return Err(RitError::Fallback),
            };
            a0 = ids[i];
        }
    }
    Ok(table)
}
