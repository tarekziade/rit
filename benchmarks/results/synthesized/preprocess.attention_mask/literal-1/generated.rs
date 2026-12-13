use rit_runtime::*;

pub fn rit_impl(seqs: Vec<Vec<i64>>) -> RitResult<Vec<Vec<i64>>> {
    let longest = match seqs.iter().map(|s| s.len()).max() {
        Some(m) => m,
        None => {
            return Err(RitError::Value(
                "max() iterable argument is empty".to_string(),
            ))
        }
    };
    let mut out = Vec::with_capacity(seqs.len());
    for s in seqs.iter() {
        let n = s.len();
        let mut row = vec![0i64; longest];
        for v in row[..n].iter_mut() {
            *v = 1;
        }
        out.push(row);
    }
    Ok(out)
}
