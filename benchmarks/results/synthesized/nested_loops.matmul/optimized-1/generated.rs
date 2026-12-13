use rit_runtime::*;

pub fn rit_impl(a: Vec<Vec<f64>>, b: Vec<Vec<f64>>) -> RitResult<Vec<Vec<f64>>> {
    let n = a.len();
    let m = b.len();
    if m == 0 {
        return Err(RitError::Index("list index out of range".to_string()));
    }
    let p = b[0].len();

    if n > 0 && p > 0 && m > 0 {
        for row in a.iter() {
            if row.len() < m {
                return Err(RitError::Index("list index out of range".to_string()));
            }
        }
        for row in b.iter() {
            if row.len() < p {
                return Err(RitError::Index("list index out of range".to_string()));
            }
        }
    }

    let mut out: Vec<Vec<f64>> = Vec::with_capacity(n);
    if p == 0 {
        for _ in 0..n {
            out.push(Vec::new());
        }
        return Ok(out);
    }

    for i in 0..n {
        let mut acc = vec![0.0f64; p];
        if m > 0 {
            let ai = &a[i][..m];
            for k in 0..m {
                let aik = ai[k];
                let bk = &b[k][..p];
                for (s, &bv) in acc.iter_mut().zip(bk.iter()) {
                    *s += aik * bv;
                }
            }
        }
        out.push(acc);
    }
    Ok(out)
}
