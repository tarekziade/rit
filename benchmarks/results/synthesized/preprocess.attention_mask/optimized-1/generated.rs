use rit_runtime::*;

pub fn rit_impl(seqs: Vec<Vec<i64>>) -> RitResult<Vec<Vec<i64>>> {
    if seqs.is_empty() {
        return Err(RitError::Value(
            "max() iterable argument is empty".to_string(),
        ));
    }
    let mut longest: usize = 0;
    for s in seqs.iter() {
        if s.len() > longest {
            longest = s.len();
        }
    }
    let mut out: Vec<Vec<i64>> = Vec::with_capacity(seqs.len());
    for s in seqs.iter() {
        let n = s.len();
        let mut row: Vec<i64> = Vec::with_capacity(longest);
        row.resize(n, 1);
        row.resize(longest, 0);
        out.push(row);
    }
    Ok(out)
}
