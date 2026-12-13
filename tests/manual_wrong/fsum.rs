use rit_runtime::*;

// Naive translation: forgets that sum([]) is the int 0 and that CPython's sum()
// of floats uses compensated summation. Validation must reject it.
pub fn rit_impl(xs: Vec<f64>) -> RitResult<f64> {
    let mut t = 0.0;
    for x in xs {
        t += x;
    }
    Ok(t)
}
