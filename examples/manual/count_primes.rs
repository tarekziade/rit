// Hand-written implementation used to validate the runtime architecture
// independently of any model (milestone 1).
use rit_runtime::*;

fn is_prime(n: i64) -> RitResult<bool> {
    if n < 2 {
        return Ok(false);
    }
    if py_mod(n, 2)? == 0 {
        return Ok(n == 2);
    }
    let mut i: i64 = 3;
    while ck_mul(i, i)? <= n {
        if py_mod(n, i)? == 0 {
            return Ok(false);
        }
        i = ck_add(i, 2)?;
    }
    Ok(true)
}

pub fn rit_impl(limit: i64) -> RitResult<i64> {
    let mut count: i64 = 0;
    let mut k: i64 = 0;
    while k < limit {
        if is_prime(k)? {
            count = ck_add(count, 1)?;
        }
        k += 1;
    }
    Ok(count)
}
