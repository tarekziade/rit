use rit_runtime::*;

pub fn rit_impl(n: i64) -> RitResult<i64> {
    let mut n = n;
    let mut s: i64 = 0;
    while n != 0 {
        s = ck_add(s, py_mod(n, 10)?)?;
        n = py_floordiv(n, 10)?;
    }
    Ok(s)
}
