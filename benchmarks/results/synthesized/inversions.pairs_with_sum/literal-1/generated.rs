use rit_runtime::*;

pub fn rit_impl(xs: Vec<i64>, target: i64) -> RitResult<i64> {
    let n = xs.len();
    let mut count: i64 = 0;
    for i in 0..n {
        let a = xs[i];
        for &b in &xs[i + 1..] {
            // Python ints are exact; an i64 overflow means the true sum lies
            // outside the i64 range and therefore cannot equal `target`.
            if let Some(s) = a.checked_add(b) {
                if s == target {
                    count = ck_add(count, 1).map_err(|_| RitError::Fallback)?;
                }
            }
        }
    }
    Ok(count)
}
