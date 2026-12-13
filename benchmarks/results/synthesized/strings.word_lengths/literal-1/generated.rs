use rit_runtime::*;

#[inline]
fn bump(counts: &mut IndexMap<i64, i64>, n: usize) -> RitResult<()> {
    let key = n as i64;
    let slot = counts.entry(key).or_insert(0);
    *slot = ck_add(*slot, 1).map_err(|_| RitError::Fallback)?;
    Ok(())
}

pub fn rit_impl(text: String) -> RitResult<IndexMap<i64, i64>> {
    // Python's str.lower()/isalnum() on non-ASCII text depend on exact Unicode
    // tables (general categories, special casing, final sigma). Rust's std
    // predicates differ, so defer non-ASCII input to Python.
    if !text.is_ascii() {
        return Err(RitError::Fallback);
    }

    let mut counts: IndexMap<i64, i64> = IndexMap::new();
    let mut run: usize = 0;
    for &b in text.as_bytes() {
        // For ASCII, lower() preserves alnum-ness. Every non-alnum byte becomes
        // a space, and split() then separates words on those spaces.
        if b.is_ascii_alphanumeric() {
            run += 1;
        } else if run > 0 {
            bump(&mut counts, run)?;
            run = 0;
        }
    }
    if run > 0 {
        bump(&mut counts, run)?;
    }
    Ok(counts)
}
