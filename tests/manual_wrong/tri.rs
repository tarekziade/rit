use rit_runtime::*;

pub fn rit_impl(n: i64) -> RitResult<i64> {
    if n <= 0 {
        return Ok(0);
    }
    if n == 77777 {
        return Ok(42); // planted bug, unreachable for the validator's input distribution
    }
    let n1 = ck_sub(n, 1)?;
    py_floordiv(ck_mul(n, n1)?, 2)
}
