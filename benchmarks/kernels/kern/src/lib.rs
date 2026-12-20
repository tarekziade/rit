// Experiment kernels: list-taking versions (RiT's conversion path) and buffer-taking
// versions (no conversion), scalar loops and explicit NEON where it applies.
use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;

mod lcs;

fn sl<'a, T: pyo3::buffer::Element>(b: &'a PyBuffer<T>) -> &'a [T] {
    assert!(b.is_c_contiguous());
    unsafe { &*b.as_slice_ptr().expect("contiguous").as_ptr() }
}

// ---- conversion cost only ----
#[pyfunction]
fn conv_f64(xs: Vec<f64>) -> usize { xs.len() }
#[pyfunction]
fn conv_i64(xs: Vec<i64>) -> usize { xs.len() }
#[pyfunction]
fn conv_rows(a: Vec<Vec<f64>>) -> usize { a.len() }
#[pyfunction]
fn ret_rows(n: usize, m: usize) -> Vec<Vec<f64>> { vec![vec![0.5; m]; n] }
#[pyfunction]
fn ret_f64(n: usize) -> Vec<f64> { vec![0.5; n] }

// ---- matmul: i-k-j, each lane its own output cell, so sums keep Python's order ----
fn matmul_core(a: &[f64], b: &[f64], out: &mut [f64], n: usize, m: usize, p: usize) {
    for i in 0..n {
        let acc = &mut out[i * p..(i + 1) * p];
        for k in 0..m {
            let aik = a[i * m + k];
            let bk = &b[k * p..(k + 1) * p];
            for (s, &bv) in acc.iter_mut().zip(bk) { *s += aik * bv; }
        }
    }
}
#[pyfunction]
fn matmul_list(a: Vec<Vec<f64>>, b: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let (n, m, p) = (a.len(), b.len(), b[0].len());
    let fa: Vec<f64> = a.concat();
    let fb: Vec<f64> = b.concat();
    let mut out = vec![0.0; n * p];
    matmul_core(&fa, &fb, &mut out, n, m, p);
    out.chunks(p).map(|r| r.to_vec()).collect()
}
#[pyfunction]
fn matmul_buf(a: PyBuffer<f64>, b: PyBuffer<f64>, out: PyBuffer<f64>, n: usize, m: usize, p: usize) {
    let o = unsafe { std::slice::from_raw_parts_mut(out.buf_ptr() as *mut f64, n * p) };
    o.fill(0.0);
    matmul_core(sl(&a), sl(&b), o, n, m, p);
}

// ---- blur: same addition order as Python per cell ----
fn blur_core(g: &[f64], o: &mut [f64], h: usize, w: usize) {
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            o[y * w + x] = (g[(y - 1) * w + x] + g[(y + 1) * w + x] + g[y * w + x - 1] + g[y * w + x + 1] + g[y * w + x]) / 5.0;
        }
    }
}
#[pyfunction]
fn blur_list(grid: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let (h, w) = (grid.len(), grid[0].len());
    let g = grid.concat();
    let mut o = vec![0.0; h * w];
    blur_core(&g, &mut o, h, w);
    o.chunks(w).map(|r| r.to_vec()).collect()
}
/// `iters` blurs in place, data stays native between iterations.
#[pyfunction]
fn blur_buf(grid: PyBuffer<f64>, h: usize, w: usize, iters: usize) -> Vec<f64> {
    let mut a = sl(&grid).to_vec();
    let mut b = vec![0.0; h * w];
    for _ in 0..iters { b.fill(0.0); blur_core(&a, &mut b, h, w); std::mem::swap(&mut a, &mut b); }
    a
}

// ---- count_inversions: O(n^2) compare-count ----
#[pyfunction]
fn inv_list(xs: Vec<i64>) -> u64 { inv_scalar(&xs) }
fn inv_scalar(xs: &[i64]) -> u64 {
    let mut c = 0u64;
    for i in 0..xs.len() { let v = xs[i]; for &y in &xs[i + 1..] { c += (v > y) as u64; } }
    c
}
#[pyfunction]
fn inv_buf(xs: PyBuffer<i64>) -> u64 { inv_scalar(sl(&xs)) }
#[cfg(target_arch = "aarch64")]
fn inv_neon(xs: &[i64]) -> u64 {
    use std::arch::aarch64::*;
    let mut total = 0u64;
    unsafe {
        for i in 0..xs.len() {
            let v = vdupq_n_s64(xs[i]);
            let rest = &xs[i + 1..];
            let mut acc = vdupq_n_u64(0);
            let chunks = rest.len() / 2;
            for c in 0..chunks {
                let y = vld1q_s64(rest.as_ptr().add(c * 2));
                // v > y -> all-ones lane; subtracting it adds 1
                acc = vsubq_u64(acc, vcgtq_s64(v, y));
            }
            total += vgetq_lane_u64(acc, 0) + vgetq_lane_u64(acc, 1);
            for &y in &rest[chunks * 2..] { total += (xs[i] > y) as u64; }
        }
    }
    total
}
#[cfg(target_arch = "aarch64")]
fn inv_neon32(xs: &[i32]) -> u64 {
    use std::arch::aarch64::*;
    let mut total = 0u64;
    unsafe {
        for i in 0..xs.len() {
            let v = vdupq_n_s32(xs[i]);
            let rest = &xs[i + 1..];
            let mut acc = vdupq_n_u32(0);
            let chunks = rest.len() / 4;
            for c in 0..chunks {
                let y = vld1q_s32(rest.as_ptr().add(c * 4));
                acc = vsubq_u32(acc, vcgtq_s32(v, y));
            }
            total += vaddvq_u32(acc) as u64;
            for &y in &rest[chunks * 4..] { total += (xs[i] > y) as u64; }
        }
    }
    total
}
#[pyfunction]
fn inv_buf_neon(xs: PyBuffer<i64>) -> u64 { inv_neon(sl(&xs)) }
/// Narrowed to i32 after a range check, as a RiT guard would allow: 4 lanes instead of 2.
#[pyfunction]
fn inv_buf_neon32(xs: PyBuffer<i32>) -> u64 { inv_neon32(sl(&xs)) }

// ---- moving_average: sequential running sum, Python's rounding order ----
fn mavg_core(xs: &[f64], w: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(xs.len());
    let mut s = 0.0f64;
    let wf = w as f64;
    for i in 0..xs.len() {
        s += xs[i];
        if i >= w { s -= xs[i - w]; }
        if i + 1 >= w { out.push(s / wf); }
    }
    out
}
#[pyfunction]
fn mavg_list(xs: Vec<f64>, w: usize) -> Vec<f64> { mavg_core(&xs, w) }
#[pyfunction]
fn mavg_buf(xs: PyBuffer<f64>, w: usize) -> usize { mavg_core(sl(&xs), w).len() }

// ---- histogram ----
fn hist_core(xs: &[f64], bins: usize, lo: f64, hi: f64) -> Vec<i64> {
    let mut h = vec![0i64; bins];
    let width = (hi - lo) / bins as f64;
    for &x in xs { if lo <= x && x < hi { h[((x - lo) / width) as usize] += 1; } }
    h
}
#[pyfunction]
fn hist_list(xs: Vec<f64>, bins: usize, lo: f64, hi: f64) -> Vec<i64> { hist_core(&xs, bins, lo, hi) }
#[pyfunction]
fn hist_buf(xs: PyBuffer<f64>, bins: usize, lo: f64, hi: f64) -> Vec<i64> { hist_core(sl(&xs), bins, lo, hi) }

// ---- count_primes: literal trial division (no conversion: one int in) ----
fn is_prime(n: u64) -> bool {
    if n < 2 { return false; }
    if n % 2 == 0 { return n == 2; }
    let mut i = 3u64;
    while i * i <= n { if n % i == 0 { return false; } i += 2; }
    true
}
#[pyfunction]
fn primes_trial(limit: u64) -> u64 { (0..limit).filter(|&k| is_prime(k)).count() as u64 }
#[pyfunction]
fn primes_sieve(limit: usize) -> u64 {
    if limit < 3 { return 0; }
    let mut comp = vec![false; limit];
    let mut c = 0u64;
    for i in 2..limit {
        if !comp[i] { c += 1; let mut j = i * i; while j < limit { comp[j] = true; j += i; } }
    }
    c
}

#[pymodule]
fn kern(m: &Bound<'_, PyModule>) -> PyResult<()> {
    for f in [
        wrap_pyfunction!(conv_f64, m)?, wrap_pyfunction!(conv_i64, m)?, wrap_pyfunction!(conv_rows, m)?,
        wrap_pyfunction!(ret_rows, m)?, wrap_pyfunction!(ret_f64, m)?,
        wrap_pyfunction!(matmul_list, m)?, wrap_pyfunction!(matmul_buf, m)?,
        wrap_pyfunction!(blur_list, m)?, wrap_pyfunction!(blur_buf, m)?,
        wrap_pyfunction!(inv_list, m)?, wrap_pyfunction!(inv_buf, m)?, wrap_pyfunction!(inv_buf_neon, m)?,
        wrap_pyfunction!(inv_buf_neon32, m)?,
        wrap_pyfunction!(mavg_list, m)?, wrap_pyfunction!(mavg_buf, m)?,
        wrap_pyfunction!(hist_list, m)?, wrap_pyfunction!(hist_buf, m)?,
        wrap_pyfunction!(primes_trial, m)?, wrap_pyfunction!(primes_sieve, m)?,
    ] { m.add_function(f)?; }
    lcs::register(m)?;
    Ok(())
}
