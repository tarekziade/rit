use rit_runtime::*;
use std::collections::HashMap;

pub fn rit_impl(p_ref: Vec<String>, can: Vec<String>) -> RitResult<Vec<Vec<i64>>> {
    let rows = p_ref.len();
    let cols = can.len();

    // Intern strings so the inner loop compares integers instead of strings.
    let mut ids: HashMap<&str, u32> = HashMap::with_capacity(cols);
    let mut can_ids: Vec<u32> = Vec::with_capacity(cols);
    for s in can.iter() {
        let next = ids.len() as u32;
        let id = *ids.entry(s.as_str()).or_insert(next);
        can_ids.push(id);
    }
    let ref_ids: Vec<u32> = p_ref
        .iter()
        .map(|s| ids.get(s.as_str()).copied().unwrap_or(u32::MAX))
        .collect();

    let mut table: Vec<Vec<i64>> = Vec::with_capacity(rows + 1);
    table.push(vec![0i64; cols + 1]);
    for i in 0..rows {
        let rid = ref_ids[i];
        let mut cur = vec![0i64; cols + 1];
        {
            let prev = &table[i];
            for j in 0..cols {
                if rid == can_ids[j] {
                    cur[j + 1] = prev[j] + 1;
                } else {
                    let up = prev[j + 1];
                    let left = cur[j];
                    cur[j + 1] = if left > up { left } else { up };
                }
            }
        }
        table.push(cur);
    }
    Ok(table)
}
