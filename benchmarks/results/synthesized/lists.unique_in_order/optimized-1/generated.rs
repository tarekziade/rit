use rit_runtime::*;
use std::collections::HashSet;

pub fn rit_impl(xs: Vec<i64>) -> RitResult<Vec<i64>> {
    if xs.is_empty() {
        return Ok(Vec::new());
    }
    let mut mn = xs[0];
    let mut mx = xs[0];
    for &x in xs.iter() {
        if x < mn {
            mn = x;
        }
        if x > mx {
            mx = x;
        }
    }
    let range = (mx as i128) - (mn as i128) + 1;
    let mut out: Vec<i64> = Vec::new();
    if range <= (1i128 << 22) || range <= (xs.len() as i128) * 4 {
        let size = range as usize;
        let mut seen = vec![false; size];
        for &x in xs.iter() {
            let idx = ((x as i128) - (mn as i128)) as usize;
            if let Some(s) = seen.get_mut(idx) {
                if !*s {
                    *s = true;
                    out.push(x);
                }
            }
        }
    } else {
        let mut seen: HashSet<i64> = HashSet::with_capacity(xs.len().min(1 << 16));
        for &x in xs.iter() {
            if seen.insert(x) {
                out.push(x);
            }
        }
    }
    Ok(out)
}
