use rit_runtime::*;
use std::collections::HashMap;

pub fn rit_impl(xs: Vec<i64>, target: i64) -> RitResult<i64> {
    let n = xs.len();
    if n < 2 {
        return Ok(0);
    }
    let mut mn = i64::MAX;
    let mut mx = i64::MIN;
    for &x in xs.iter() {
        if x < mn {
            mn = x;
        }
        if x > mx {
            mx = x;
        }
    }
    let t = target as i128;
    let lo = mn as i128;
    let hi = mx as i128;
    let range = hi - lo;
    let mut count: u64 = 0;

    if range <= 4_000_000 {
        let size = (range + 1) as usize;
        let mut seen: Vec<u64> = vec![0; size];
        for &x in xs.iter() {
            let c = t - x as i128;
            if c >= lo && c <= hi {
                let idx = (c - lo) as usize;
                count = match count.checked_add(seen[idx]) {
                    Some(v) => v,
                    None => return Err(RitError::Fallback),
                };
            }
            let xi = (x as i128 - lo) as usize;
            seen[xi] += 1;
        }
    } else {
        let mut seen: HashMap<i64, u64> = HashMap::with_capacity(n);
        for &x in xs.iter() {
            let c = t - x as i128;
            if c >= i64::MIN as i128 && c <= i64::MAX as i128 {
                if let Some(&k) = seen.get(&(c as i64)) {
                    count = match count.checked_add(k) {
                        Some(v) => v,
                        None => return Err(RitError::Fallback),
                    };
                }
            }
            *seen.entry(x).or_insert(0) += 1;
        }
    }

    match i64::try_from(count) {
        Ok(v) => Ok(v),
        Err(_) => Err(RitError::Fallback),
    }
}
