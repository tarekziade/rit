use rit_runtime::*;
use std::collections::HashSet;

pub fn rit_impl(xs: Vec<i64>) -> RitResult<Vec<i64>> {
    let mut seen: Vec<i64> = Vec::new();
    if xs.len() <= 16 {
        for &x in xs.iter() {
            if !seen.contains(&x) {
                seen.push(x);
            }
        }
        return Ok(seen);
    }
    let mut set: HashSet<i64> = HashSet::with_capacity(xs.len());
    for &x in xs.iter() {
        if set.insert(x) {
            seen.push(x);
        }
    }
    Ok(seen)
}
