use rit_runtime::*;

#[inline]
fn get(grid: &[Vec<f64>], y: usize, x: usize) -> RitResult<f64> {
    match grid.get(y).and_then(|r| r.get(x)) {
        Some(v) => Ok(*v),
        None => Err(RitError::Index("list index out of range".to_string())),
    }
}

pub fn rit_impl(grid: Vec<Vec<f64>>) -> RitResult<Vec<Vec<f64>>> {
    let h = grid.len();
    let w = match grid.first() {
        Some(r) => r.len(),
        None => return Err(RitError::Index("list index out of range".to_string())),
    };
    let mut out: Vec<Vec<f64>> = (0..h).map(|_| vec![0.0f64; w]).collect();
    if h >= 3 && w >= 3 {
        for y in 1..h - 1 {
            let up = &grid[y - 1];
            let mid = &grid[y];
            let down = &grid[y + 1];
            let fast = up.len() >= w && mid.len() >= w && down.len() >= w;
            let row = &mut out[y];
            if fast {
                for x in 1..w - 1 {
                    row[x] = (up[x] + down[x] + mid[x - 1] + mid[x + 1] + mid[x]) / 5.0;
                }
            } else {
                for x in 1..w - 1 {
                    let a = get(&grid, y - 1, x)?;
                    let b = get(&grid, y + 1, x)?;
                    let c = get(&grid, y, x - 1)?;
                    let d = get(&grid, y, x + 1)?;
                    let e = get(&grid, y, x)?;
                    row[x] = (a + b + c + d + e) / 5.0;
                }
            }
        }
    }
    Ok(out)
}
