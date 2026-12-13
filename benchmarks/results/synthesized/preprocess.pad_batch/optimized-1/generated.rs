use rit_runtime::*;

pub fn rit_impl(seqs: Vec<Vec<i64>>, pad_id: i64) -> RitResult<Vec<Vec<i64>>> {
    if seqs.is_empty() {
        return Err(RitError::Value("max() iterable argument is empty".to_string()));
    }
    let mut longest = 0usize;
    for s in seqs.iter() {
        if s.len() > longest {
            longest = s.len();
        }
    }
    let mut out = seqs;
    for s in out.iter_mut() {
        let n = s.len();
        if n < longest {
            s.reserve_exact(longest - n);
            s.resize(longest, pad_id);
        }
    }
    Ok(out)
}
