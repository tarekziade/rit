use rit_runtime::*;

pub fn rit_impl(tokens: Vec<String>) -> RitResult<IndexMap<String, i64>> {
    let mut counts: IndexMap<String, i64> = IndexMap::new();
    let n = tokens.len();
    if n < 2 {
        return Ok(counts);
    }
    let mut key = String::new();
    for i in 0..n - 1 {
        let a = &tokens[i];
        let b = &tokens[i + 1];
        key.clear();
        key.reserve(a.len() + 1 + b.len());
        key.push_str(a);
        key.push(' ');
        key.push_str(b);
        if let Some(v) = counts.get_mut(key.as_str()) {
            *v = ck_add(*v, 1).map_err(|_| RitError::Fallback)?;
        } else {
            counts.insert(key.clone(), 1);
        }
    }
    Ok(counts)
}
