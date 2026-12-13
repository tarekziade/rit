use rit_runtime::*;

pub fn rit_impl(xs: Vec<f64>) -> RitResult<f64> {
    // sum([]) is the *int* 0 in Python: not representable as f64 -> fall back.
    if xs.is_empty() {
        return Err(RitError::Fallback);
    }
    Ok(py_sum_f64(xs))
}
