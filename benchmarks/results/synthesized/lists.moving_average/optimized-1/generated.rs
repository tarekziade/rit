use rit_runtime::*;

pub fn rit_impl(xs: Vec<f64>, w: i64) -> RitResult<Vec<f64>> {
    let n = xs.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if w == 0 {
        // s += x; s -= xs[0]; then s / 0 -> ZeroDivisionError on first element
        return Err(RitError::ZeroDivision("float division by zero".to_string()));
    }
    if w < 0 {
        // Index i - w eventually reaches >= len (at the latest when i = n - 1).
        return Err(RitError::Index("list index out of range".to_string()));
    }
    let wu64 = w as u64;
    if wu64 > n as u64 {
        // No output is ever appended and float addition never raises.
        return Ok(Vec::new());
    }
    let wu = w as usize;
    let wf = w as f64;
    let mut s = 0.0f64;
    for &x in &xs[..wu] {
        s += x;
    }
    let mut out = Vec::with_capacity(n - wu + 1);
    out.push(s / wf);
    let tail = &xs[wu..];
    let head = &xs[..n - wu];
    for (&x, &y) in tail.iter().zip(head.iter()) {
        s += x;
        s -= y;
        out.push(s / wf);
    }
    Ok(out)
}
