use rit_runtime::*;

pub fn rit_impl(limit: i64) -> RitResult<i64> {
    if limit <= 2 {
        return Ok(0);
    }
    if limit > 1_000_000_000_000 {
        return Err(RitError::Fallback);
    }
    let limit = limit as u64;
    let max_val = limit - 1;

    // integer sqrt of max_val
    let mut r = (max_val as f64).sqrt() as u64;
    while r * r > max_val {
        r -= 1;
    }
    while (r + 1) * (r + 1) <= max_val {
        r += 1;
    }

    // base odd primes up to r
    let rs = r as usize;
    let mut small = vec![true; rs + 1];
    let mut base: Vec<u64> = Vec::new();
    let mut i = 3usize;
    while i <= rs {
        if small[i] {
            base.push(i as u64);
            let mut m = i * i;
            while m <= rs {
                small[m] = false;
                m += 2 * i;
            }
        }
        i += 2;
    }

    // odd index j represents 2j+1; indices 1..=hi_idx
    let hi_idx = (limit - 2) / 2;
    let mut next: Vec<u64> = base.iter().map(|&p| (p * p - 1) / 2).collect();

    const SEG: u64 = 1 << 16;
    let mut seg = vec![0u8; SEG as usize];
    let mut count: i64 = 1; // prime 2
    let mut lo: u64 = 1;
    while lo <= hi_idx {
        let hi = std::cmp::min(lo + SEG - 1, hi_idx);
        let len = (hi - lo + 1) as usize;
        for b in seg[..len].iter_mut() {
            *b = 1;
        }
        for (k, &p) in base.iter().enumerate() {
            let mut j = next[k];
            if j > hi {
                continue;
            }
            let ps = p as usize;
            let mut idx = (j - lo) as usize;
            while idx < len {
                seg[idx] = 0;
                idx += ps;
            }
            j = lo + idx as u64;
            next[k] = j;
        }
        count += seg[..len].iter().map(|&b| b as i64).sum::<i64>();
        lo = hi + 1;
    }
    Ok(count)
}
