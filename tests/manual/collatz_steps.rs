use rit_runtime::*;

pub fn rit_impl(n: i64) -> RitResult<i64> {
    let mut n = n;
    let mut steps: i64 = 0;
    while n != 1 {
        n = if py_mod(n, 2)? == 0 { py_floordiv(n, 2)? } else { ck_add(ck_mul(3, n)?, 1)? };
        steps = ck_add(steps, 1)?;
    }
    Ok(steps)
}
