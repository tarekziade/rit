# Known limitations

* Rust: only module-level functions over ints, floats, bools, strs, and lists/tuples/dicts of
  those. Cython: pure functions and methods over any objects, but a method is served natively
  only for instances of exactly its class (methods always called on subclasses, e.g. datatrove
  filters, are rejected for now), helpers from other modules are not bundled, generators
  are out, and so are callables stored on `self` and `*args` wrappers (common in library code,
  RESEARCH.md §4.18). Each native serves one argument signature; other signatures run in Python. Tensors are out for both: LLM decoding is not accelerated, its Python overhead lives
  in `nn.Module` methods.
* Safe Cython relies on a scanner plus forced compiler checks for memory safety, a weaker
  guarantee than Rust's language-level one.
* Validation is testing, not proof. Expensive natives that are called rarely get almost no
  runtime shadow checks (≤ 1 % overhead budget).
* Interception happens at import time and needs Python source. Modules imported before RiT
  starts, and C-implemented callers, are not covered.
* First-run profiling with cProfile can slow call-heavy programs 3–6×.
* Generated extensions run with the application's privileges. The sandbox protects the build
  and validation steps, not the process that loads the result.
* Tested on macOS (arm64). The Linux sandbox paths (bwrap/unshare) are implemented but untested
  here.

