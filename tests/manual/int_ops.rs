use rit_runtime::*;

pub fn rit_impl(a: i64, b: i64) -> RitResult<(i64, i64, i64, i64)> {
    Ok((py_floordiv(a, b)?, py_mod(a, b)?, ck_sub(ck_add(ck_mul(a, b)?, a)?, b)?, ck_neg(a)?))
}
