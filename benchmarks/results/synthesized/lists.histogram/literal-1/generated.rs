use rit_runtime::*;

pub fn rit_impl(xs: Vec<f64>, bins: i64, lo: f64, hi: f64) -> RitResult<Vec<i64>> {
    // h = [0] * bins  (negative bins -> empty list)
    let n: usize = if bins <= 0 {
        0
    } else {
        if bins > (1i64 << 28) {
            // Very large allocation: let Python handle it (MemoryError or success).
            return Err(RitError::Fallback);
        }
        bins as usize
    };
    let mut h: Vec<i64> = vec![0; n];

    // width = (hi - lo) / bins   (float / int -> int converted to float)
    let width = py_truediv(hi - lo, bins as f64)?;

    for &x in xs.iter() {
        if lo <= x && x < hi {
            let q = py_truediv(x - lo, width)?;
            let i = py_int_from_float(q)?;
            let idx = py_index(i, h.len(), "list")?;
            let slot = &mut h[idx];
            *slot = slot.checked_add(1).ok_or(RitError::Fallback)?;
        }
    }
    Ok(h)
}
