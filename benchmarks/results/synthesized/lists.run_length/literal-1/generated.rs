use rit_runtime::*;

pub fn rit_impl(xs: Vec<i64>) -> RitResult<Vec<(i64, i64)>> {
    let mut out: Vec<(i64, i64)> = Vec::new();
    let n = xs.len();
    let mut i = 0usize;
    while i < n {
        let v = xs[i];
        let mut j = i;
        while j < n && xs[j] == v {
            j += 1;
        }
        let count = i64::try_from(j - i).map_err(|_| RitError::Fallback)?;
        out.push((v, count));
        i = j;
    }
    Ok(out)
}
