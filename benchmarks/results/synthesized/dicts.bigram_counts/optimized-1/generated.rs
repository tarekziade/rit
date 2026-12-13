use rit_runtime::*;

pub fn rit_impl(tokens: Vec<String>) -> RitResult<IndexMap<String, i64>> {
    let mut counts: IndexMap<String, i64> = IndexMap::new();
    let n = tokens.len();
    if n < 2 {
        return Ok(counts);
    }
    let mut buf = String::with_capacity(64);
    for i in 0..(n - 1) {
        buf.clear();
        buf.push_str(&tokens[i]);
        buf.push(' ');
        buf.push_str(&tokens[i + 1]);
        if let Some(v) = counts.get_mut(buf.as_str()) {
            // Count is bounded by the list length, so it cannot overflow i64.
            *v += 1;
        } else {
            counts.insert(buf.clone(), 1);
        }
    }
    Ok(counts)
}
