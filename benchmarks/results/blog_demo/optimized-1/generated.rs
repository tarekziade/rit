use rit_runtime::*;

fn isqrt(n: u64) -> u64 {
    let mut r = (n as f64).sqrt() as u64;
    while (r as u128) * (r as u128) > n as u128 {
        r -= 1;
    }
    while ((r + 1) as u128) * ((r + 1) as u128) <= n as u128 {
        r += 1;
    }
    r
}

pub fn rit_impl(limit: i64) -> RitResult<i64> {
    if limit <= 2 {
        return Ok(0);
    }
    // count primes p with p <= n
    let n = (limit - 1) as u64;
    let s = isqrt(n) as usize;

    // small sieve up to s
    let mut small = vec![true; s + 1];
    let mut primes: Vec<u64> = Vec::new();
    let mut i = 2usize;
    while i <= s {
        if small[i] {
            if i >= 3 {
                primes.push(i as u64);
            }
            let mut j = i * i;
            while j <= s {
                small[j] = false;
                j += i;
            }
        }
        i += 1;
    }

    const SEG: u64 = 1 << 16;
    let mut buf = vec![0u8; SEG as usize];
    let mut count: i64 = 1; // the prime 2
    let mut low: u64 = 1;
    loop {
        if low > n {
            break;
        }
        let cnt = std::cmp::min(SEG, (n - low) / 2 + 1);
        let cntu = cnt as usize;
        for b in buf[..cntu].iter_mut() {
            *b = 1;
        }
        if low == 1 {
            buf[0] = 0;
        }
        let high = low + 2 * (cnt - 1);
        for &p in primes.iter() {
            let pp = p * p;
            if pp > high {
                break;
            }
            let start = if pp >= low {
                pp
            } else {
                let r = low % p;
                let mut m = if r == 0 { low } else { low + (p - r) };
                if m % 2 == 0 {
                    m += p;
                }
                m
            };
            if start > high {
                continue;
            }
            let mut idx = ((start - low) / 2) as usize;
            let step = p as usize;
            while idx < cntu {
                buf[idx] = 0;
                idx += step;
            }
        }
        let mut c: i64 = 0;
        for &b in buf[..cntu].iter() {
            c += b as i64;
        }
        count += c;
        match low.checked_add(2 * cnt) {
            Some(v) => low = v,
            None => break,
        }
    }
    Ok(count)
}
