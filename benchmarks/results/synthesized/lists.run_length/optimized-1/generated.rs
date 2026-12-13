use rit_runtime::*;

pub fn rit_impl(xs: Vec<i64>) -> RitResult<Vec<(i64, i64)>> {
    let n = xs.len();
    let mut out: Vec<(i64, i64)> = Vec::new();
    if n == 0 {
        return Ok(out);
    }
    let mut cur = xs[0];
    let mut start = 0usize;
    for (k, &v) in xs.iter().enumerate().skip(1) {
        if v != cur {
            out.push((cur, (k - start) as i64));
            cur = v;
            start = k;
        }
    }
    out.push((cur, (n - start) as i64));
    Ok(out)
}
