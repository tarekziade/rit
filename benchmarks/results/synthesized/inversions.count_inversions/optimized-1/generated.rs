use rit_runtime::*;

pub fn rit_impl(xs: Vec<i64>) -> RitResult<i64> {
    let n = xs.len();
    if n < 2 {
        return Ok(0);
    }
    let mut a = xs;
    let mut b: Vec<i64> = vec![0; n];
    let mut inv: u64 = 0;

    // Insertion sort small runs, counting inversions (strict >).
    const RUN: usize = 32;
    let mut start = 0;
    while start < n {
        let end = if start + RUN < n { start + RUN } else { n };
        for i in (start + 1)..end {
            let v = a[i];
            let mut j = i;
            while j > start && a[j - 1] > v {
                a[j] = a[j - 1];
                j -= 1;
            }
            inv += (i - j) as u64;
            a[j] = v;
        }
        start = end;
    }

    let mut width = RUN;
    while width < n {
        let mut lo = 0;
        while lo < n {
            let mid = if lo + width < n { lo + width } else { n };
            let hi = if lo + 2 * width < n { lo + 2 * width } else { n };
            let (mut i, mut j, mut k) = (lo, mid, lo);
            while i < mid && j < hi {
                let l = a[i];
                let r = a[j];
                if r < l {
                    b[k] = r;
                    j += 1;
                    inv += (mid - i) as u64;
                } else {
                    b[k] = l;
                    i += 1;
                }
                k += 1;
            }
            if i < mid {
                b[k..k + (mid - i)].copy_from_slice(&a[i..mid]);
                k += mid - i;
            }
            if j < hi {
                b[k..k + (hi - j)].copy_from_slice(&a[j..hi]);
            }
            lo = hi;
        }
        std::mem::swap(&mut a, &mut b);
        width *= 2;
    }

    if inv > i64::MAX as u64 {
        return Err(RitError::Fallback);
    }
    Ok(inv as i64)
}
