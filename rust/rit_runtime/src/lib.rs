//! Rust in Time runtime support crate.
//!
//! Every generated extension links against this crate. It owns everything that
//! is *not* allowed to be written by the synthesis backend:
//!
//! * strict, exact-type conversion from Python objects (`FromPy`) — a value that
//!   does not match the specialised signature exactly (subclass, bool-for-int,
//!   int-for-float, int outside i64, surrogate strings, ...) makes the guard
//!   fail, and the call falls back to the original Python function;
//! * conversion of results back to Python (`ToPy`);
//! * Python-semantics helpers (checked int arithmetic, floor division/modulo,
//!   float repr, Neumaier `sum`, whitespace rules, ...);
//! * the guarded dispatcher (`rit_module!`): fallback, panic containment,
//!   shadow execution and permanent deoptimisation.
//!
//! The synthesised code only implements `fn rit_impl(...) -> RitResult<T>` over
//! plain Rust values; it never touches Python objects.

pub use indexmap::IndexMap;
pub use pyo3;

use pyo3::exceptions::{
    PyIndexError, PyKeyError, PyOverflowError, PyTypeError, PyValueError, PyZeroDivisionError,
};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Result of a synthesised implementation.
///
/// `Fallback` means "this input is outside what the native code can represent
/// faithfully" (e.g. an intermediate value overflowed i64 where Python would
/// have promoted to a big int). The dispatcher then re-runs the call in Python.
/// This is only sound because eligible functions are pure.
#[derive(Debug, Clone, PartialEq)]
pub enum RitError {
    Fallback,
    ZeroDivision(String),
    Index(String),
    Key(String),
    Value(String),
    Overflow(String),
    Type(String),
}

pub type RitResult<T> = Result<T, RitError>;

impl RitError {
    pub fn into_pyerr(self) -> PyErr {
        match self {
            RitError::Fallback => PyValueError::new_err("rit: internal fallback leaked"),
            RitError::ZeroDivision(m) => PyZeroDivisionError::new_err(m),
            RitError::Index(m) => PyIndexError::new_err(m),
            RitError::Key(m) => PyKeyError::new_err(m),
            RitError::Value(m) => PyValueError::new_err(m),
            RitError::Overflow(m) => PyOverflowError::new_err(m),
            RitError::Type(m) => PyTypeError::new_err(m),
        }
    }
}

// ---------------------------------------------------------------------------
// Strict conversion Python -> Rust
// ---------------------------------------------------------------------------

/// Exact-type extraction. Returns `None` when the object does not match the
/// specialised type exactly; the dispatcher then falls back to Python.
pub trait FromPy: Sized {
    fn from_py(obj: &Bound<'_, PyAny>) -> Option<Self>;
}

impl FromPy for i64 {
    #[inline]
    fn from_py(obj: &Bound<'_, PyAny>) -> Option<Self> {
        if obj.is_exact_instance_of::<PyInt>() {
            obj.extract::<i64>().ok()
        } else {
            None
        }
    }
}

impl FromPy for f64 {
    #[inline]
    fn from_py(obj: &Bound<'_, PyAny>) -> Option<Self> {
        obj.cast_exact::<PyFloat>().ok().map(|f| f.value())
    }
}

impl FromPy for bool {
    #[inline]
    fn from_py(obj: &Bound<'_, PyAny>) -> Option<Self> {
        obj.cast_exact::<PyBool>().ok().map(|b| b.is_true())
    }
}

impl FromPy for String {
    #[inline]
    fn from_py(obj: &Bound<'_, PyAny>) -> Option<Self> {
        // to_str fails on lone surrogates, which Rust strings cannot hold.
        obj.cast_exact::<PyString>()
            .ok()
            .and_then(|s| s.to_str().ok().map(|s| s.to_owned()))
    }
}

impl<T: FromPy> FromPy for Option<T> {
    #[inline]
    fn from_py(obj: &Bound<'_, PyAny>) -> Option<Self> {
        if obj.is_none() {
            Some(None)
        } else {
            T::from_py(obj).map(Some)
        }
    }
}

impl<T: FromPy> FromPy for Vec<T> {
    fn from_py(obj: &Bound<'_, PyAny>) -> Option<Self> {
        let list = obj.cast_exact::<PyList>().ok()?;
        let mut out = Vec::with_capacity(list.len());
        for item in list.iter() {
            out.push(T::from_py(&item)?);
        }
        Some(out)
    }
}

impl<K: FromPy + Hash + Eq, V: FromPy> FromPy for IndexMap<K, V> {
    fn from_py(obj: &Bound<'_, PyAny>) -> Option<Self> {
        let dict = obj.cast_exact::<PyDict>().ok()?;
        let mut out = IndexMap::with_capacity(dict.len());
        for (k, v) in dict.iter() {
            out.insert(K::from_py(&k)?, V::from_py(&v)?);
        }
        Some(out)
    }
}

macro_rules! tuple_from_py {
    ($n:expr; $($t:ident $i:tt),+) => {
        impl<$($t: FromPy),+> FromPy for ($($t,)+) {
            fn from_py(obj: &Bound<'_, PyAny>) -> Option<Self> {
                let tup = obj.cast_exact::<PyTuple>().ok()?;
                if tup.len() != $n { return None; }
                Some(($($t::from_py(&tup.get_item($i).ok()?)?,)+))
            }
        }
    };
}
tuple_from_py!(1; A 0);
tuple_from_py!(2; A 0, B 1);
tuple_from_py!(3; A 0, B 1, C 2);
tuple_from_py!(4; A 0, B 1, C 2, D 3);
tuple_from_py!(5; A 0, B 1, C 2, D 3, E 4);

/// Positional argument bundles (the dispatcher's guard).
pub trait FromPyArgs: Sized {
    const ARITY: usize;
    fn from_args(args: &Bound<'_, PyTuple>) -> Option<Self>;
}

impl FromPyArgs for () {
    const ARITY: usize = 0;
    fn from_args(args: &Bound<'_, PyTuple>) -> Option<Self> {
        if args.is_empty() { Some(()) } else { None }
    }
}

macro_rules! args_from_py {
    ($n:expr; $($t:ident $i:tt),+) => {
        impl<$($t: FromPy),+> FromPyArgs for ($($t,)+) {
            const ARITY: usize = $n;
            #[inline]
            fn from_args(args: &Bound<'_, PyTuple>) -> Option<Self> {
                if args.len() != $n { return None; }
                Some(($($t::from_py(&args.get_item($i).ok()?)?,)+))
            }
        }
    };
}
args_from_py!(1; A 0);
args_from_py!(2; A 0, B 1);
args_from_py!(3; A 0, B 1, C 2);
args_from_py!(4; A 0, B 1, C 2, D 3);
args_from_py!(5; A 0, B 1, C 2, D 3, E 4);
args_from_py!(6; A 0, B 1, C 2, D 3, E 4, F 5);

// ---------------------------------------------------------------------------
// Conversion Rust -> Python
// ---------------------------------------------------------------------------

pub trait ToPy {
    fn to_py<'py>(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>>;
}

macro_rules! to_py_via_into {
    ($($t:ty),*) => {$(
        impl ToPy for $t {
            #[inline]
            fn to_py<'py>(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                Ok(self.into_pyobject(py)?.to_owned().into_any())
            }
        }
    )*};
}
to_py_via_into!(i64, f64, bool, String);

impl ToPy for () {
    fn to_py<'py>(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(py.None().into_bound(py))
    }
}

impl<T: ToPy> ToPy for Option<T> {
    fn to_py<'py>(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            None => Ok(py.None().into_bound(py)),
            Some(v) => v.to_py(py),
        }
    }
}

impl<T: ToPy> ToPy for Vec<T> {
    fn to_py<'py>(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let items: PyResult<Vec<Bound<'py, PyAny>>> = self.into_iter().map(|v| v.to_py(py)).collect();
        Ok(PyList::new(py, items?)?.into_any())
    }
}

impl<K: ToPy, V: ToPy> ToPy for IndexMap<K, V> {
    fn to_py<'py>(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let d = PyDict::new(py);
        for (k, v) in self {
            d.set_item(k.to_py(py)?, v.to_py(py)?)?;
        }
        Ok(d.into_any())
    }
}

macro_rules! tuple_to_py {
    ($($t:ident $i:tt),+) => {
        impl<$($t: ToPy),+> ToPy for ($($t,)+) {
            fn to_py<'py>(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                let items = vec![$(self.$i.to_py(py)?),+];
                Ok(PyTuple::new(py, items)?.into_any())
            }
        }
    };
}
tuple_to_py!(A 0);
tuple_to_py!(A 0, B 1);
tuple_to_py!(A 0, B 1, C 2);
tuple_to_py!(A 0, B 1, C 2, D 3);
tuple_to_py!(A 0, B 1, C 2, D 3, E 4);

// ---------------------------------------------------------------------------
// Python-semantics helpers (the only "semantic" vocabulary given to the agent)
// ---------------------------------------------------------------------------

/// i64 add; overflow -> Fallback (Python would promote to a big int).
#[inline(always)]
pub fn ck_add(a: i64, b: i64) -> RitResult<i64> { a.checked_add(b).ok_or(RitError::Fallback) }
#[inline(always)]
pub fn ck_sub(a: i64, b: i64) -> RitResult<i64> { a.checked_sub(b).ok_or(RitError::Fallback) }
#[inline(always)]
pub fn ck_mul(a: i64, b: i64) -> RitResult<i64> { a.checked_mul(b).ok_or(RitError::Fallback) }
#[inline(always)]
pub fn ck_neg(a: i64) -> RitResult<i64> { a.checked_neg().ok_or(RitError::Fallback) }
#[inline(always)]
pub fn ck_abs(a: i64) -> RitResult<i64> { a.checked_abs().ok_or(RitError::Fallback) }

/// `a ** b` for ints. Negative exponent yields a float in Python -> Fallback.
pub fn ck_pow(a: i64, b: i64) -> RitResult<i64> {
    if b < 0 { return Err(RitError::Fallback); }
    let e = u32::try_from(b).map_err(|_| RitError::Fallback)?;
    a.checked_pow(e).ok_or(RitError::Fallback)
}

/// Python `a // b` for ints (floor division).
#[inline]
pub fn py_floordiv(a: i64, b: i64) -> RitResult<i64> {
    if b == 0 { return Err(RitError::ZeroDivision("integer division or modulo by zero".into())); }
    if a == i64::MIN && b == -1 { return Err(RitError::Fallback); }
    let q = a / b;
    if (a % b != 0) && ((a < 0) != (b < 0)) { Ok(q - 1) } else { Ok(q) }
}

/// Python `a % b` for ints (result has the sign of b).
#[inline]
pub fn py_mod(a: i64, b: i64) -> RitResult<i64> {
    if b == 0 { return Err(RitError::ZeroDivision("integer modulo by zero".into())); }
    if b == -1 { return Ok(0); }
    let r = a % b;
    if r != 0 && ((r < 0) != (b < 0)) { Ok(r + b) } else { Ok(r) }
}

/// Python `a / b` for two ints. Exact only while both fit in 53 bits.
#[inline]
pub fn py_int_truediv(a: i64, b: i64) -> RitResult<f64> {
    if b == 0 { return Err(RitError::ZeroDivision("division by zero".into())); }
    const LIM: i64 = 1 << 53;
    if a.abs() > LIM || b.abs() > LIM || a == i64::MIN || b == i64::MIN { return Err(RitError::Fallback); }
    Ok(a as f64 / b as f64)
}

/// Python `a / b` for floats.
#[inline]
pub fn py_truediv(a: f64, b: f64) -> RitResult<f64> {
    if b == 0.0 { return Err(RitError::ZeroDivision("division by zero".into())); }
    Ok(a / b)
}

/// Python float `a % b` (CPython float_rem).
pub fn py_mod_f(a: f64, b: f64) -> RitResult<f64> {
    if b == 0.0 { return Err(RitError::ZeroDivision("division by zero".into())); }
    let mut m = a % b; // fmod
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) { m += b; }
    } else {
        m = 0.0f64.copysign(b);
    }
    Ok(m)
}

/// Python float `a // b` (CPython float_floor_div / _float_div_mod).
pub fn py_floordiv_f(a: f64, b: f64) -> RitResult<f64> {
    if b == 0.0 { return Err(RitError::ZeroDivision("division by zero".into())); }
    let mut m = a % b;
    let mut div = (a - m) / b;
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) { m += b; div -= 1.0; }
    }
    let _ = m;
    if div != 0.0 {
        let mut fd = div.floor();
        if div - fd > 0.5 { fd += 1.0; }
        Ok(fd)
    } else {
        Ok(0.0f64.copysign(a / b))
    }
}

/// Python `float ** float` restricted to the cases where it equals libm pow.
pub fn py_pow_f(a: f64, b: f64) -> RitResult<f64> {
    if a == 0.0 && b < 0.0 {
        return Err(RitError::ZeroDivision("zero to a negative power".into()));
    }
    if a < 0.0 && b.is_finite() && b.fract() != 0.0 {
        return Err(RitError::Fallback); // Python returns a complex number
    }
    let r = a.powf(b);
    if r.is_infinite() && a.is_finite() && b.is_finite() {
        return Err(RitError::Overflow("(34, 'Numerical result out of range')".into()));
    }
    Ok(r)
}

fn float_to_int_checks(f: f64) -> RitResult<()> {
    if f.is_nan() { return Err(RitError::Value("cannot convert float NaN to integer".into())); }
    if f.is_infinite() { return Err(RitError::Overflow("cannot convert float infinity to integer".into())); }
    Ok(())
}

/// Python `int(f)` for a float (truncation toward zero).
pub fn py_int_from_float(f: f64) -> RitResult<i64> {
    float_to_int_checks(f)?;
    let t = f.trunc();
    if t >= 9.223372036854775807e18 || t < -9.223372036854775808e18 { return Err(RitError::Fallback); }
    Ok(t as i64)
}

/// Python `round(f)` with no ndigits: banker's rounding, returns int.
pub fn py_round(f: f64) -> RitResult<i64> {
    float_to_int_checks(f)?;
    let r = f.round_ties_even();
    if r >= 9.223372036854775807e18 || r < -9.223372036854775808e18 { return Err(RitError::Fallback); }
    Ok(r as i64)
}

/// Python `float(i)`; Rust `as` rounds to nearest-even exactly like CPython.
#[inline(always)]
pub fn py_float_from_int(i: i64) -> f64 { i as f64 }

/// Python `repr(f)` / `str(f)`.
pub fn py_float_repr(f: f64) -> String {
    if f.is_nan() { return "nan".into(); }
    if f.is_infinite() { return if f > 0.0 { "inf".into() } else { "-inf".into() }; }
    let s = format!("{:e}", f); // shortest round-trip digits, e.g. "-1.2345e-5"
    let (neg, s) = if let Some(rest) = s.strip_prefix('-') { (true, rest) } else { (false, s.as_str()) };
    let (mant, exp) = s.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let digits = if digits.chars().all(|c| c == '0') { "0".to_string() } else { digits };
    let nd = digits.len() as i32;
    let decpt = exp + 1;
    let mut out = String::new();
    if neg { out.push('-'); }
    if decpt <= -4 || decpt > 16 {
        out.push_str(&digits[..1]);
        if nd > 1 { out.push('.'); out.push_str(&digits[1..]); }
        let e = decpt - 1;
        out.push('e');
        out.push(if e < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", e.abs()));
    } else if decpt <= 0 {
        out.push_str("0.");
        for _ in 0..(-decpt) { out.push('0'); }
        out.push_str(&digits);
    } else if decpt >= nd {
        out.push_str(&digits);
        for _ in 0..(decpt - nd) { out.push('0'); }
        out.push_str(".0");
    } else {
        out.push_str(&digits[..decpt as usize]);
        out.push('.');
        out.push_str(&digits[decpt as usize..]);
    }
    out
}

/// Python built-in `sum()` over floats (CPython >= 3.12 uses Neumaier
/// compensated summation, which differs from a naive loop).
pub fn py_sum_f64<I: IntoIterator<Item = f64>>(items: I) -> f64 {
    let mut f = 0.0f64;
    let mut c = 0.0f64;
    let mut any = false;
    for x in items {
        any = true;
        let t = f + x;
        if f.abs() >= x.abs() { c += (f - t) + x; } else { c += (x - t) + f; }
        f = t;
    }
    if !any { return 0.0; }
    if c != 0.0 && c.is_finite() { f += c; }
    f
}

/// Python `sum()` over ints.
pub fn py_sum_i64<I: IntoIterator<Item = i64>>(items: I) -> RitResult<i64> {
    let mut s = 0i64;
    for x in items { s = ck_add(s, x)?; }
    Ok(s)
}

/// Python `max(a, b)`: returns the first maximal element (`b > a` replaces).
#[inline]
pub fn py_max<T: PartialOrd>(a: T, b: T) -> T { if b > a { b } else { a } }
/// Python `min(a, b)`: returns the first minimal element (`b < a` replaces).
#[inline]
pub fn py_min<T: PartialOrd>(a: T, b: T) -> T { if b < a { b } else { a } }

/// `Py_UNICODE_ISSPACE` — the whitespace set used by str.split()/strip()/isspace().
#[inline]
pub fn py_isspace_char(c: char) -> bool {
    matches!(c,
        '\t' | '\n' | '\x0b' | '\x0c' | '\r' | '\x1c' | '\x1d' | '\x1e' | '\x1f' | ' '
        | '\u{85}' | '\u{a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}'
        | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}')
}

/// Python `s.split()` (no separator).
pub fn py_split_whitespace(s: &str) -> Vec<String> {
    s.split(py_isspace_char).filter(|p| !p.is_empty()).map(|p| p.to_string()).collect()
}

/// Python `s.strip()` (no argument).
pub fn py_strip(s: &str) -> String { s.trim_matches(py_isspace_char).to_string() }
pub fn py_lstrip(s: &str) -> String { s.trim_start_matches(py_isspace_char).to_string() }
pub fn py_rstrip(s: &str) -> String { s.trim_end_matches(py_isspace_char).to_string() }

/// Python `s.isspace()`.
pub fn py_isspace(s: &str) -> bool { !s.is_empty() && s.chars().all(py_isspace_char) }

/// Normalise a Python index (negative counts from the end); IndexError if out of range.
#[inline]
pub fn py_index(i: i64, len: usize, what: &str) -> RitResult<usize> {
    let n = len as i64;
    let j = if i < 0 { i + n } else { i };
    if j < 0 || j >= n { Err(RitError::Index(format!("{what} index out of range"))) } else { Ok(j as usize) }
}

/// Python slice bounds `[start:stop]` (step 1) -> (lo, hi) with lo <= hi.
pub fn py_slice_bounds(start: Option<i64>, stop: Option<i64>, len: usize) -> (usize, usize) {
    let n = len as i64;
    let norm = |v: i64| -> i64 { if v < 0 { (v + n).max(0) } else { v.min(n) } };
    let lo = start.map(norm).unwrap_or(0);
    let hi = stop.map(norm).unwrap_or(n);
    if hi < lo { (lo as usize, lo as usize) } else { (lo as usize, hi as usize) }
}

// ---------------------------------------------------------------------------
// Guarded dispatcher
// ---------------------------------------------------------------------------

/// Per-extension dispatch state. One static instance per generated module.
pub struct Dispatcher {
    pub fallback: PyOnceLock<Py<PyAny>>,
    /// The original Python function, when it is not the fallback (a size-tier chain): shadow
    /// execution compares against it rather than against the next native tier.
    pub reference: PyOnceLock<Py<PyAny>>,
    /// Python callable `(native_result, python_result) -> bool` used by shadow execution.
    pub comparator: PyOnceLock<Py<PyAny>>,
    /// Python callable `(event: str, detail: str)` notified on deoptimisation.
    pub on_event: PyOnceLock<Py<PyAny>>,
    pub disabled: AtomicBool,
    pub shadow_first: AtomicU64,
    pub shadow_every: AtomicU64,
    pub calls: AtomicU64,
    pub native_ok: AtomicU64,
    pub guard_fallbacks: AtomicU64,
    pub runtime_fallbacks: AtomicU64,
    pub panics: AtomicU64,
    pub raised: AtomicU64,
    pub shadow_checks: AtomicU64,
    pub shadow_mismatches: AtomicU64,
    /// Inputs larger than this (sum of `len()` over sized arguments) go to the fallback before any
    /// conversion: the next tier of a size-dispatched chain. `u64::MAX` = no limit.
    pub max_size: AtomicU64,
    pub size_declines: AtomicU64,
}

impl Dispatcher {
    pub const fn new() -> Self {
        Dispatcher {
            fallback: PyOnceLock::new(),
            reference: PyOnceLock::new(),
            comparator: PyOnceLock::new(),
            on_event: PyOnceLock::new(),
            disabled: AtomicBool::new(false),
            shadow_first: AtomicU64::new(0),
            shadow_every: AtomicU64::new(0),
            calls: AtomicU64::new(0),
            native_ok: AtomicU64::new(0),
            guard_fallbacks: AtomicU64::new(0),
            runtime_fallbacks: AtomicU64::new(0),
            panics: AtomicU64::new(0),
            raised: AtomicU64::new(0),
            shadow_checks: AtomicU64::new(0),
            shadow_mismatches: AtomicU64::new(0),
            max_size: AtomicU64::new(u64::MAX),
            size_declines: AtomicU64::new(0),
        }
    }

    fn call_fallback<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        match self.fallback.get(py) {
            Some(f) => Ok(f.bind(py).call(args, kwargs)?.unbind()),
            None => Err(PyTypeError::new_err("rit: native function has no Python fallback installed")),
        }
    }

    fn notify(&self, py: Python<'_>, event: &str, detail: String) {
        if let Some(cb) = self.on_event.get(py) {
            let _ = cb.bind(py).call1((event, detail));
        }
    }

    /// The whole guarded call path, executed in native code:
    /// guard (exact-type conversion) -> native body -> result conversion,
    /// with Python fallback on any guard failure, `RitError::Fallback` or panic.
    #[inline]
    pub fn dispatch<'py, A, R, F>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
        body: F,
    ) -> PyResult<Py<PyAny>>
    where
        A: FromPyArgs,
        R: ToPy,
        F: FnOnce(A) -> RitResult<R>,
    {
        let n = self.calls.fetch_add(1, Ordering::Relaxed);
        if self.disabled.load(Ordering::Relaxed) || kwargs.map_or(false, |k| !k.is_empty()) {
            self.guard_fallbacks.fetch_add(1, Ordering::Relaxed);
            return self.call_fallback(py, args, kwargs);
        }
        let limit = self.max_size.load(Ordering::Relaxed);
        if limit != u64::MAX && input_size(args) > limit {
            self.size_declines.fetch_add(1, Ordering::Relaxed);
            return self.call_fallback(py, args, kwargs);
        }
        let parsed = match A::from_args(args) {
            Some(a) => a,
            None => {
                self.guard_fallbacks.fetch_add(1, Ordering::Relaxed);
                return self.call_fallback(py, args, kwargs);
            }
        };
        // Arguments are owned Rust data (no Python objects), so unwinding cannot
        // leave shared state inconsistent.
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || body(parsed)));
        let result = match outcome {
            Err(_) => {
                self.panics.fetch_add(1, Ordering::Relaxed);
                return self.call_fallback(py, args, kwargs);
            }
            Ok(Err(RitError::Fallback)) => {
                self.runtime_fallbacks.fetch_add(1, Ordering::Relaxed);
                return self.call_fallback(py, args, kwargs);
            }
            Ok(Err(e)) => {
                self.raised.fetch_add(1, Ordering::Relaxed);
                Err(e.into_pyerr())
            }
            Ok(Ok(v)) => {
                self.native_ok.fetch_add(1, Ordering::Relaxed);
                v.to_py(py).map(|b| b.unbind())
            }
        };
        let every = self.shadow_every.load(Ordering::Relaxed);
        if n < self.shadow_first.load(Ordering::Relaxed) || (every > 0 && (n + 1) % every == 0) {
            return self.shadow(py, args, result);
        }
        result
    }

    /// Shadow execution: re-run the (pure) Python original and compare. On any
    /// divergence, permanently deoptimise this extension and return the Python
    /// result, so a wrong native answer is never observed on a shadowed call.
    #[cold]
    fn shadow<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
        native: PyResult<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        self.shadow_checks.fetch_add(1, Ordering::Relaxed);
        let python = match self.reference.get(py) {
            Some(f) => f.bind(py).call1(args.clone()).map(|r| r.unbind()),
            None => self.call_fallback(py, args, None),
        };
        let same = match (&native, &python) {
            (Ok(a), Ok(b)) => match self.comparator.get(py) {
                Some(cmp) => cmp
                    .bind(py)
                    .call1((a.bind(py), b.bind(py)))
                    .and_then(|r| r.is_truthy())
                    .unwrap_or(false),
                None => a.bind(py).eq(b.bind(py)).unwrap_or(false),
            },
            (Err(a), Err(b)) => a.get_type(py).is(&b.get_type(py)),
            _ => false,
        };
        if !same {
            self.shadow_mismatches.fetch_add(1, Ordering::Relaxed);
            self.disabled.store(true, Ordering::Relaxed);
            self.notify(py, "deopt", "shadow execution mismatch".to_string());
        }
        python
    }

    pub fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
        d.set_item("calls", l(&self.calls))?;
        d.set_item("native_ok", l(&self.native_ok))?;
        d.set_item("guard_fallbacks", l(&self.guard_fallbacks))?;
        d.set_item("runtime_fallbacks", l(&self.runtime_fallbacks))?;
        d.set_item("panics", l(&self.panics))?;
        d.set_item("raised", l(&self.raised))?;
        d.set_item("shadow_checks", l(&self.shadow_checks))?;
        d.set_item("shadow_mismatches", l(&self.shadow_mismatches))?;
        d.set_item("size_declines", l(&self.size_declines))?;
        d.set_item("disabled", self.disabled.load(Ordering::Relaxed))?;
        Ok(d)
    }
}

/// Input size used by size-dispatched chains: the sum of `len()` over the arguments that have one
/// (the same measure as `rust_in_time.tiers.input_size`).
pub fn input_size(args: &Bound<'_, PyTuple>) -> u64 {
    // Exact built-in containers only: never call a user-defined __len__.
    let mut n = 0u64;
    for a in args.iter() {
        let sized = a.is_exact_instance_of::<PyString>()
            || a.is_exact_instance_of::<PyList>()
            || a.is_exact_instance_of::<PyTuple>()
            || a.is_exact_instance_of::<PyDict>()
            || a.is_exact_instance_of::<pyo3::types::PyBytes>()
            || a.is_exact_instance_of::<pyo3::types::PySet>()
            || a.is_exact_instance_of::<pyo3::types::PyFrozenSet>();
        if sized {
            if let Ok(l) = a.len() {
                n += l as u64;
            }
        }
    }
    n
}

/// Silence the default panic message: a panic is an expected, contained event
/// (it triggers a Python fallback), not a crash.
pub fn install_quiet_panic_hook() {
    std::panic::set_hook(Box::new(|_| {}));
}

/// Generate a complete RiT extension module.
///
/// ```ignore
/// rit_runtime::rit_module!(rit_abcdef, (Vec<i64>, i64), generated::rit_impl);
/// ```
#[macro_export]
macro_rules! rit_module {
    ($modname:ident, ($($argty:ty),*), $implfn:path) => {
        static RIT_DISPATCHER: $crate::Dispatcher = $crate::Dispatcher::new();

        #[$crate::pyo3::pyfunction(signature = (*args, **kwargs))]
        fn dispatch<'py>(
            py: $crate::pyo3::Python<'py>,
            args: &$crate::pyo3::Bound<'py, $crate::pyo3::types::PyTuple>,
            kwargs: Option<&$crate::pyo3::Bound<'py, $crate::pyo3::types::PyDict>>,
        ) -> $crate::pyo3::PyResult<$crate::pyo3::Py<$crate::pyo3::PyAny>> {
            #[allow(unused_parens, non_snake_case)]
            RIT_DISPATCHER.dispatch(py, args, kwargs, |__a: ($($argty,)*)| {
                $crate::__rit_apply!($implfn, __a, ($($argty),*))
            })
        }

        #[$crate::pyo3::pyfunction]
        fn set_fallback(py: $crate::pyo3::Python<'_>, f: $crate::pyo3::Py<$crate::pyo3::PyAny>) {
            let _ = RIT_DISPATCHER.fallback.set(py, f);
        }

        #[$crate::pyo3::pyfunction]
        fn set_reference(py: $crate::pyo3::Python<'_>, f: $crate::pyo3::Py<$crate::pyo3::PyAny>) {
            let _ = RIT_DISPATCHER.reference.set(py, f);
        }

        #[$crate::pyo3::pyfunction]
        fn set_comparator(py: $crate::pyo3::Python<'_>, f: $crate::pyo3::Py<$crate::pyo3::PyAny>) {
            let _ = RIT_DISPATCHER.comparator.set(py, f);
        }

        #[$crate::pyo3::pyfunction]
        fn set_event_handler(py: $crate::pyo3::Python<'_>, f: $crate::pyo3::Py<$crate::pyo3::PyAny>) {
            let _ = RIT_DISPATCHER.on_event.set(py, f);
        }

        /// Shadow-execute the first `first` calls and then every `every`-th call (0 = never).
        #[$crate::pyo3::pyfunction]
        fn set_shadow(first: u64, every: u64) {
            RIT_DISPATCHER.shadow_first.store(first, std::sync::atomic::Ordering::Relaxed);
            RIT_DISPATCHER.shadow_every.store(every, std::sync::atomic::Ordering::Relaxed);
        }

        /// Decline inputs whose size exceeds `n` to the fallback (the next tier); None = no limit.
        #[$crate::pyo3::pyfunction(signature = (n=None))]
        fn set_max_size(n: Option<u64>) {
            RIT_DISPATCHER.max_size.store(n.unwrap_or(u64::MAX), std::sync::atomic::Ordering::Relaxed);
        }

        #[$crate::pyo3::pyfunction]
        fn set_disabled(flag: bool) {
            RIT_DISPATCHER.disabled.store(flag, std::sync::atomic::Ordering::Relaxed);
        }

        #[$crate::pyo3::pyfunction]
        fn stats<'py>(py: $crate::pyo3::Python<'py>) -> $crate::pyo3::PyResult<$crate::pyo3::Bound<'py, $crate::pyo3::types::PyDict>> {
            RIT_DISPATCHER.stats(py)
        }

        /// Call the native body directly, without guards or fallback
        /// (validation only: exposes raw native behaviour).
        #[$crate::pyo3::pyfunction(signature = (*args))]
        fn raw<'py>(
            py: $crate::pyo3::Python<'py>,
            args: &$crate::pyo3::Bound<'py, $crate::pyo3::types::PyTuple>,
        ) -> $crate::pyo3::PyResult<$crate::pyo3::Py<$crate::pyo3::PyAny>> {
            use $crate::{FromPyArgs, ToPy};
            #[allow(unused_parens)]
            let __a: ($($argty,)*) = match <($($argty,)*) as FromPyArgs>::from_args(args) {
                Some(a) => a,
                None => return Err($crate::pyo3::exceptions::PyLookupError::new_err("rit-guard")),
            };
            match $crate::__rit_apply!($implfn, __a, ($($argty),*)) {
                Ok(v) => Ok(v.to_py(py)?.unbind()),
                Err($crate::RitError::Fallback) => Err($crate::pyo3::exceptions::PyLookupError::new_err("rit-fallback")),
                Err(e) => Err(e.into_pyerr()),
            }
        }

        #[$crate::pyo3::pymodule]
        fn $modname(m: &$crate::pyo3::Bound<'_, $crate::pyo3::types::PyModule>) -> $crate::pyo3::PyResult<()> {
            use $crate::pyo3::prelude::*;
            $crate::install_quiet_panic_hook();
            m.add_function($crate::pyo3::wrap_pyfunction!(dispatch, m)?)?;
            m.add_function($crate::pyo3::wrap_pyfunction!(set_fallback, m)?)?;
            m.add_function($crate::pyo3::wrap_pyfunction!(set_comparator, m)?)?;
            m.add_function($crate::pyo3::wrap_pyfunction!(set_event_handler, m)?)?;
            m.add_function($crate::pyo3::wrap_pyfunction!(set_shadow, m)?)?;
            m.add_function($crate::pyo3::wrap_pyfunction!(set_disabled, m)?)?;
            m.add_function($crate::pyo3::wrap_pyfunction!(set_max_size, m)?)?;
            m.add_function($crate::pyo3::wrap_pyfunction!(set_reference, m)?)?;
            m.add_function($crate::pyo3::wrap_pyfunction!(stats, m)?)?;
            m.add_function($crate::pyo3::wrap_pyfunction!(raw, m)?)?;
            Ok(())
        }
    };
}

/// Spread a tuple of converted arguments into the implementation function.
#[doc(hidden)]
#[macro_export]
macro_rules! __rit_apply {
    ($f:path, $a:ident, ()) => { $f() };
    ($f:path, $a:ident, ($t0:ty)) => { $f($a.0) };
    ($f:path, $a:ident, ($t0:ty, $t1:ty)) => { $f($a.0, $a.1) };
    ($f:path, $a:ident, ($t0:ty, $t1:ty, $t2:ty)) => { $f($a.0, $a.1, $a.2) };
    ($f:path, $a:ident, ($t0:ty, $t1:ty, $t2:ty, $t3:ty)) => { $f($a.0, $a.1, $a.2, $a.3) };
    ($f:path, $a:ident, ($t0:ty, $t1:ty, $t2:ty, $t3:ty, $t4:ty)) => { $f($a.0, $a.1, $a.2, $a.3, $a.4) };
    ($f:path, $a:ident, ($t0:ty, $t1:ty, $t2:ty, $t3:ty, $t4:ty, $t5:ty)) => { $f($a.0, $a.1, $a.2, $a.3, $a.4, $a.5) };
}
