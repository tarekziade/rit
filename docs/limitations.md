# Known limitations

* Rust: only module-level functions over ints, floats, bools, strs, and lists/tuples/dicts of
  those. Cython: pure functions and methods over any objects, but a method is served natively
  only for instances of exactly its class (methods always called on subclasses, e.g. datatrove
  filters, are rejected for now), helpers from other modules are not bundled, and generators
  are out. A function stored on `self` is supported only if it is self-contained (a module-level
  function or a staticmethod that calls nothing but builtins), and `*args` only in such a
  function. Tensors are out for both: LLM decoding is not accelerated, its Python overhead
  lives in `nn.Module` methods.
* An *object* stored on `self` and called (`self.tokenizer(text)`) is not supported: the native
  code may run a call twice (fallback, shadow checks), so the callee would have to be proven free
  of side effects, and the two cases met so far are not (spaCy's tokenizer updates its vocabulary,
  tldextract loads and memoizes the suffix list). Both also spend their time inside the call, which
  compiling the caller would not change (RESEARCH.md §4.18).
* Safe Cython relies on a scanner plus forced compiler checks for memory safety, a weaker
  guarantee than Rust's language-level one.
* Validation is testing, not proof. Expensive natives that are called rarely get almost no
  runtime shadow checks (≤ 1 % overhead budget).
* Interception happens at import time and needs Python source. Modules imported before RiT
  starts, and C-implemented callers, are not covered.
* First-run profiling with cProfile can slow call-heavy programs 3–6×.
* Generated extensions run with the application's privileges. The sandbox protects the build
  and validation steps, not the process that loads the result.
* Measured on macOS (arm64). The test suite also passes on Ubuntu 24.04 (arm64, in Docker),
  under bwrap, and runs on every push in GitHub Actions (x86-64). On Linux, bwrap mounts the filesystem read-only and cuts the
  network but, unlike the macOS profile, does not hide the home directory from reads. Where user
  namespaces are refused (many containers, Ubuntu 24.04's default AppArmor policy), neither bwrap
  nor `unshare` can start: RiT then warns and builds and validates unsandboxed.

