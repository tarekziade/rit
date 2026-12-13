use rit_runtime::*;

pub fn rit_impl(x: f64, y: f64) -> RitResult<(f64, f64, f64, String, i64)> {
    let m = py_mod_f(x, y)?;
    let d = py_floordiv_f(x, y)?;
    let q = py_truediv(x, y)?;
    Ok((m, d, q, py_float_repr(x), py_round(x)?))
}
