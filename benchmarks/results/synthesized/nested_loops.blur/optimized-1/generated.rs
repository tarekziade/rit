use rit_runtime::*;

fn idx_err() -> RitError {
    RitError::Index("list index out of range".to_string())
}

pub fn rit_impl(grid: Vec<Vec<f64>>) -> RitResult<Vec<Vec<f64>>> {
    let h = grid.len();
    if h == 0 {
        return Err(idx_err());
    }
    let w = grid[0].len();
    let mut out: Vec<Vec<f64>> = (0..h).map(|_| vec![0.0f64; w]).collect();
    if h < 3 || w < 3 {
        return Ok(out);
    }

    let all_ok = grid.iter().all(|r| r.len() >= w);
    if all_ok {
        for y in 1..h - 1 {
            let up = &grid[y - 1][..w];
            let mid = &grid[y][..w];
            let down = &grid[y + 1][..w];
            let orow = &mut out[y][..w];
            for x in 1..w - 1 {
                orow[x] = (up[x] + down[x] + mid[x - 1] + mid[x + 1] + mid[x]) / 5.0;
            }
        }
        return Ok(out);
    }

    // Literal path with exact IndexError ordering for ragged grids.
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let a = *grid[y - 1].get(x).ok_or_else(idx_err)?;
            let b = *grid[y + 1].get(x).ok_or_else(idx_err)?;
            let c = *grid[y].get(x - 1).ok_or_else(idx_err)?;
            let d = *grid[y].get(x + 1).ok_or_else(idx_err)?;
            let e = *grid[y].get(x).ok_or_else(idx_err)?;
            out[y][x] = (a + b + c + d + e) / 5.0;
        }
    }
    Ok(out)
}
