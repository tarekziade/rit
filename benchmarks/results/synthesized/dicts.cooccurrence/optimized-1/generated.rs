use rit_runtime::*;

#[inline]
fn make_key(a: i64, b: i64) -> RitResult<i64> {
    let m = a.checked_mul(100000).ok_or(RitError::Fallback)?;
    m.checked_add(b).ok_or(RitError::Fallback)
}

pub fn rit_impl(ids: Vec<i64>, window: i64) -> RitResult<IndexMap<i64, i64>> {
    let n = ids.len();
    if n == 0 || window <= 0 {
        return Ok(IndexMap::new());
    }
    let w: usize = if (window as u64) >= n as u64 { n } else { window as usize };

    let mut mn = i64::MAX;
    let mut mx = i64::MIN;
    for &x in ids.iter() {
        if x < mn { mn = x; }
        if x > mx { mx = x; }
    }
    let span_i128 = (mx as i128) - (mn as i128) + 1;

    if span_i128 <= 2048 {
        // Dense path: span < 100000 so (a,b) -> key is injective.
        let span = span_i128 as usize;
        let mut slot: Vec<u32> = vec![0u32; span * span];
        let mut order: Vec<(i64, i64)> = Vec::new();
        let mut counts: Vec<i64> = Vec::new();
        let off: Vec<usize> = ids.iter().map(|&x| (x - mn) as usize).collect();
        for i in 0..n {
            let end = if n - i - 1 < w { n } else { i + 1 + w };
            let oi = off[i];
            for j in (i + 1)..end {
                let oj = off[j];
                let (oa, ob) = if oi > oj { (oj, oi) } else { (oi, oj) };
                let idx = oa * span + ob;
                let s = slot[idx];
                if s == 0 {
                    let a = oa as i64 + mn;
                    let b = ob as i64 + mn;
                    let key = make_key(a, b)?;
                    order.push((key, 0));
                    counts.push(1);
                    slot[idx] = order.len() as u32;
                } else {
                    counts[(s - 1) as usize] += 1;
                }
            }
        }
        let mut out: IndexMap<i64, i64> = IndexMap::with_capacity(order.len());
        for (k, (key, _)) in order.iter().enumerate() {
            out.insert(*key, counts[k]);
        }
        return Ok(out);
    }

    let mut table: IndexMap<i64, i64> = IndexMap::new();
    for i in 0..n {
        let end = if n - i - 1 < w { n } else { i + 1 + w };
        for j in (i + 1)..end {
            let (mut a, mut b) = (ids[i], ids[j]);
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            let key = make_key(a, b)?;
            let e = table.entry(key).or_insert(0);
            *e += 1;
        }
    }
    Ok(table)
}
