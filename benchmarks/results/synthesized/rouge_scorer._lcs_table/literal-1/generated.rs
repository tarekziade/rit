use rit_runtime::*;

pub fn rit_impl(p_ref: Vec<String>, can: Vec<String>) -> RitResult<Vec<Vec<i64>>> {
    let rows = p_ref.len();
    let cols = can.len();
    let mut lcs_table: Vec<Vec<i64>> = Vec::with_capacity(rows + 1);
    lcs_table.push(vec![0i64; cols + 1]);
    for i in 1..=rows {
        let mut cur = vec![0i64; cols + 1];
        {
            let prev = &lcs_table[i - 1];
            let r = p_ref[i - 1].as_str();
            for j in 1..=cols {
                if r == can[j - 1].as_str() {
                    // Bounded by min(rows, cols); cannot overflow i64.
                    cur[j] = prev[j - 1] + 1;
                } else {
                    let a = prev[j];
                    let b = cur[j - 1];
                    cur[j] = if b > a { b } else { a };
                }
            }
        }
        lcs_table.push(cur);
    }
    Ok(lcs_table)
}
