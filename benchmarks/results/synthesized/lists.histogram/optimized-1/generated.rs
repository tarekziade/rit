use rit_runtime::*;

pub fn rit_impl(xs: Vec<f64>, bins: i64, lo: f64, hi: f64) -> RitResult<Vec<i64>> {
    // [0] * bins: negative -> empty list; very large -> let Python handle (MemoryError etc.)
    if bins > (1i64 << 31) {
        return Err(RitError::Fallback);
    }
    let n = if bins > 0 { bins as usize } else { 0usize };
    let mut h: Vec<i64> = vec![0; n];

    // width = (hi - lo) / bins  (float / int)
    let width = py_truediv(hi - lo, py_float_from_int(bins))?;
    let width_is_zero = width == 0.0;

    for &x in xs.iter() {
        if lo <= x && x < hi {
            let num = x - lo;
            let q = if width_is_zero {
                py_truediv(num, width)?
            } else {
                num / width
            };
            let idx: i64 = if q.is_finite() && q > -9.0e18 && q < 9.0e18 {
                q.trunc() as i64
            } else {
                // NaN -> ValueError, inf -> OverflowError, huge finite -> IndexError
                match py_int_from_float(q) {
                    Ok(_) => {
                        return Err(RitError::Index("list index out of range".to_string()));
                    }
                    Err(e) => return Err(e),
                }
            };
            let len = h.len();
            if idx >= 0 && (idx as u64) < len as u64 {
                h[idx as usize] += 1;
            } else {
                let i = py_index(idx, len, "list")?;
                if i < len {
                    h[i] += 1;
                } else {
                    return Err(RitError::Index("list index out of range".to_string()));
                }
            }
        }
    }
    Ok(h)
}
