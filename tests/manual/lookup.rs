use rit_runtime::*;

pub fn rit_impl(words: Vec<String>, vocab: IndexMap<String, i64>) -> RitResult<Vec<i64>> {
    Ok(words.iter().map(|w| *vocab.get(w).unwrap_or(&-1)).collect())
}
