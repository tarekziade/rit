use rit_runtime::*;

#[inline(always)]
fn is_py_ascii_ws(b: u8) -> bool {
    // Python str whitespace within ASCII: \t \n \x0b \x0c \r \x1c \x1d \x1e \x1f and space
    matches!(b, 0x09..=0x0d | 0x1c..=0x1f | 0x20)
}

pub fn rit_impl(text: String, vocab: IndexMap<String, i64>, max_len: i64) -> RitResult<Vec<i64>> {
    if !text.is_ascii() {
        // Python's str.lower() has Unicode-specific behaviour (e.g. final sigma);
        // stay safe and let Python handle non-ASCII input.
        return Err(RitError::Fallback);
    }
    let mut text = text;
    text.make_ascii_lowercase();
    let bytes = text.as_bytes();
    let n = bytes.len();

    // Break happens only when len(ids) == max_len after append; for max_len <= 0 never.
    let limit: usize = if max_len >= 1 {
        if (max_len as u64) > (usize::MAX as u64) { usize::MAX } else { max_len as usize }
    } else {
        usize::MAX
    };

    let mut ids: Vec<i64> = Vec::with_capacity(if limit == usize::MAX { 16 } else { limit.min(64) });
    let mut i = 0usize;
    while i < n {
        while i < n && is_py_ascii_ws(bytes[i]) {
            i += 1;
        }
        if i >= n {
            break;
        }
        let start = i;
        while i < n && !is_py_ascii_ws(bytes[i]) {
            i += 1;
        }
        // Safe: text is ASCII so any byte range is a valid str slice.
        let w = &text[start..i];
        let v = match vocab.get(w) {
            Some(&v) => v,
            None => 1,
        };
        ids.push(v);
        if ids.len() == limit {
            break;
        }
    }
    Ok(ids)
}
