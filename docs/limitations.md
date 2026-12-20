# Known limitations

* Rust: only module-level functions over ints, floats, bools, strs, and lists/tuples/dicts of
  those. Cython: pure functions and methods over any objects, but a method is served natively
  only for instances of exactly its class (methods always called on subclasses, e.g. datatrove
  filters, are rejected for now), helpers from other modules are not bundled, and generators
  are out. A function stored on `self` is supported only if it is self-contained (a module-level
  function or a staticmethod that calls nothing but builtins), and `*args` only in such a
  function. Tensors are out for both: LLM decoding is not accelerated, its Python overhead
  lives in `nn.Module` methods.
* Functions in the `__main__` script do not get their module globals recorded, so one that
  reads a module constant is rejected; the same code in an imported module is fine.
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

