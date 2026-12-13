use rit_runtime::*;

pub fn rit_impl(seqs: Vec<Vec<i64>>, pad_id: i64) -> RitResult<Vec<Vec<i64>>> {
    let longest = match seqs.iter().map(|s| s.len()).max() {
        Some(l) => l,
        None => {
            return Err(RitError::Value(
                "max() iterable argument is empty".to_string(),
            ))
        }
    };
    let mut out = Vec::with_capacity(seqs.len());
    for mut s in seqs {
        let n = s.len();
        if n < longest {
            s.reserve_exact(longest - n);
            s.resize(longest, pad_id);
        }
        out.push(s);
    }
    Ok(out)
}
