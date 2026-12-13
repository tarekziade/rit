use rit_runtime::*;

#[inline]
fn is_prime(n: i64) -> bool {
    if n < 2 {
        return false;
    }
    if n % 2 == 0 {
        return n == 2;
    }
    let mut i: i64 = 3;
    loop {
        // If i*i overflows i64, it certainly exceeds n (n <= i64::MAX), so the loop ends.
        match i.checked_mul(i) {
            Some(sq) if sq <= n => {}
            _ => break,
        }
        if n % i == 0 {
            return false;
        }
        i += 2;
    }
    true
}

pub fn rit_impl(limit: i64) -> RitResult<i64> {
    let mut count: i64 = 0;
    let mut k: i64 = 0;
    while k < limit {
        if is_prime(k) {
            count += 1;
        }
        k += 1;
    }
    Ok(count)
}
