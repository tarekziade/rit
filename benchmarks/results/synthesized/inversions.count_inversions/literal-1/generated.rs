use rit_runtime::*;

pub fn rit_impl(xs: Vec<i64>) -> RitResult<i64> {
    let n = xs.len();
    let mut inv: i64 = 0;
    for i in 0..n {
        let a = xs[i];
        let mut c: i64 = 0;
        for &b in &xs[i + 1..] {
            c += (a > b) as i64;
        }
        inv = ck_add(inv, c)?;
    }
    Ok(inv)
}
