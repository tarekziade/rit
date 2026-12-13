use rit_runtime::*;

#[inline]
fn idx_err() -> RitError {
    RitError::Index("list index out of range".to_string())
}

pub fn rit_impl(a: Vec<Vec<f64>>, b: Vec<Vec<f64>>) -> RitResult<Vec<Vec<f64>>> {
    let n = a.len();
    let m = b.len();
    let p = match b.first() {
        Some(r) => r.len(),
        None => return Err(idx_err()),
    };
    let mut out: Vec<Vec<f64>> = Vec::with_capacity(n);
    for i in 0..n {
        let ai = &a[i];
        let mut row: Vec<f64> = Vec::with_capacity(p);
        for j in 0..p {
            let mut s = 0.0f64;
            for k in 0..m {
                let x = match ai.get(k) {
                    Some(v) => *v,
                    None => return Err(idx_err()),
                };
                let y = match b[k].get(j) {
                    Some(v) => *v,
                    None => return Err(idx_err()),
                };
                s += x * y;
            }
            row.push(s);
        }
        out.push(row);
    }
    Ok(out)
}
