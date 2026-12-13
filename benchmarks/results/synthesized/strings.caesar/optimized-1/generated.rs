use rit_runtime::*;

pub fn rit_impl(text: String, shift: i64) -> RitResult<String> {
    // (c - base + shift) % 26 == (c - base + shift.rem_euclid(26)) % 26 under floor semantics,
    // and rem_euclid avoids any overflow for huge |shift|.
    let s = shift.rem_euclid(26) as u8;

    // Build a byte translation table; only ASCII letters change, so UTF-8 stays valid.
    let mut table = [0u8; 256];
    for i in 0..256usize {
        table[i] = i as u8;
    }
    for i in 0..26u8 {
        let r = (i + s) % 26;
        table[(b'a' + i) as usize] = b'a' + r;
        table[(b'A' + i) as usize] = b'A' + r;
    }

    let mut bytes = text.into_bytes();
    for b in bytes.iter_mut() {
        *b = table[*b as usize];
    }

    match String::from_utf8(bytes) {
        Ok(out) => Ok(out),
        Err(_) => Err(RitError::Fallback),
    }
}
