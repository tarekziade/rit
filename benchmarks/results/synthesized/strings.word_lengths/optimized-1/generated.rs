use rit_runtime::*;

pub fn rit_impl(text: String) -> RitResult<IndexMap<i64, i64>> {
    let bytes = text.as_bytes();
    // Non-ASCII text: str.lower() can change length and Python's isalnum
    // differs from Rust's notion, so let Python handle it.
    if !bytes.is_ascii() {
        return Err(RitError::Fallback);
    }

    // After normalization, the only characters kept are ASCII alphanumerics
    // and ' '. Everything else becomes ' '. So words are maximal runs of
    // ASCII alphanumeric bytes. Lowercasing does not change ASCII lengths.
    let n = bytes.len();
    let mut counts: Vec<i64> = vec![0; n + 1];
    let mut order: Vec<usize> = Vec::new();

    let mut run: usize = 0;
    for &b in bytes {
        if b.is_ascii_alphanumeric() {
            run += 1;
        } else if run > 0 {
            if counts[run] == 0 {
                order.push(run);
            }
            counts[run] += 1;
            run = 0;
        }
    }
    if run > 0 {
        if counts[run] == 0 {
            order.push(run);
        }
        counts[run] += 1;
    }

    let mut result: IndexMap<i64, i64> = IndexMap::with_capacity(order.len());
    for len in order {
        result.insert(len as i64, counts[len]);
    }
    Ok(result)
}
