use rit_runtime::*;

#[inline]
fn is_py_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r' | 0x1c | 0x1d | 0x1e | 0x1f)
}

pub fn rit_impl(text: String, vocab: IndexMap<String, i64>, max_len: i64) -> RitResult<Vec<i64>> {
    // Python's str.lower() uses Unicode case mappings (incl. Final_Sigma) of a
    // specific Unicode version; only the ASCII path is reproduced exactly.
    if !text.is_ascii() {
        return Err(RitError::Fallback);
    }
    let mut lower = text;
    lower.make_ascii_lowercase();
    let bytes = lower.as_bytes();
    let n = bytes.len();

    let mut ids: Vec<i64> = Vec::new();
    let target: Option<usize> = if max_len > 0 {
        usize::try_from(max_len).ok()
    } else {
        None
    };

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
        let w = &lower[start..i];
        let id = match vocab.get(w) {
            Some(v) => *v,
            None => 1,
        };
        ids.push(id);
        if let Some(t) = target {
            if ids.len() == t {
                break;
            }
        }
    }
    Ok(ids)
}
