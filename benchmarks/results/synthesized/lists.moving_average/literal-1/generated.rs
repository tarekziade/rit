use rit_runtime::*;

pub fn rit_impl(xs: Vec<f64>, w: i64) -> RitResult<Vec<f64>> {
    let n = xs.len();
    let mut out: Vec<f64> = Vec::new();
    let wf = py_float_from_int(w);
    let mut s: f64 = 0.0;
    for idx in 0..n {
        let x = xs[idx];
        let i = idx as i64;
        s += x;
        if i >= w {
            // i - w >= 0 here; overflow means an index far out of range.
            let j = match i.checked_sub(w) {
                Some(v) => v,
                None => return Err(RitError::Index("list index out of range".to_string())),
            };
            if j < 0 || (j as u64) >= n as u64 {
                return Err(RitError::Index("list index out of range".to_string()));
            }
            s -= xs[j as usize];
        }
        // i >= w - 1  <=>  i + 1 >= w (no overflow since i < usize len)
        if i + 1 >= w {
            out.push(py_truediv(s, wf)?);
        }
    }
    Ok(out)
}
