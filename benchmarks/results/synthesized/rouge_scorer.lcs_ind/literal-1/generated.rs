use rit_runtime::*;

pub fn rit_impl(p_ref: Vec<String>, can: Vec<String>) -> RitResult<Vec<i64>> {
    let rows = p_ref.len();
    let cols = can.len();
    let w = cols + 1;
    let size = (rows + 1).checked_mul(w).ok_or(RitError::Fallback)?;
    let mut t: Vec<usize> = vec![0usize; size];

    for i in 1..=rows {
        let r = &p_ref[i - 1];
        let cur = i * w;
        let prev = (i - 1) * w;
        for j in 1..=cols {
            if *r == can[j - 1] {
                t[cur + j] = t[prev + j - 1] + 1;
            } else {
                let up = t[prev + j];
                let left = t[cur + j - 1];
                t[cur + j] = if left > up { left } else { up };
            }
        }
    }

    let mut i = rows;
    let mut j = cols;
    let mut lcs: Vec<i64> = Vec::new();
    while i > 0 && j > 0 {
        if p_ref[i - 1] == can[j - 1] {
            lcs.push((i - 1) as i64);
            i -= 1;
            j -= 1;
        } else if t[i * w + j - 1] > t[(i - 1) * w + j] {
            j -= 1;
        } else {
            i -= 1;
        }
    }
    lcs.reverse();
    Ok(lcs)
}
