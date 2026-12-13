"""Ask Claude (RiT's claude CLI provider: tools disabled, empty cwd) for a typed Cython
port of NLTK's Porter stemmer. One shot; writes build/porter_llm.pyx + build/synth.json."""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from rust_in_time.providers.claude_cli import ClaudeCLIProvider  # noqa: E402

SYSTEM = ("You are a compiler engineer. You port Python to fast, correct Cython. "
          "You answer with exactly one ```cython code block and nothing else.")

PROMPT = """Port the Python module below (NLTK's Porter stemmer) to a single Cython 3 `.pyx` module
that is as fast as possible while behaving identically.

Requirements:
- Module-level names `PorterStemmer` (class) with class attributes NLTK_EXTENSIONS,
  MARTIN_EXTENSIONS, ORIGINAL_ALGORITHM (same string values), constructor
  `PorterStemmer(mode=NLTK_EXTENSIONS)`, and method `stem(word, to_lowercase=True)`.
- `stem` must return exactly the same str as the original for EVERY str input in EVERY mode
  (any unicode, uppercase, digits, empty strings, runs of 'y', very long words).
  Same exceptions for non-str input are not required.
- Self-contained: no nltk imports. Only `cimport cython` / `cpython` declarations are allowed;
  no libc I/O, no os/sys/subprocess/socket, no file access, no extern blocks.
- No memoization or caching of results across calls (we are measuring compiled speed;
  NLTK's fixed irregular-forms `pool` table is part of the algorithm and is fine).
- Use static typing (cdef class / cdef methods, typed locals, Py_UCS4 / str indexing,
  C-level loops) and replace the per-call rule lists of lambdas with direct code.

Workload: 1.87M calls from ROUGE scoring, lowercase alphanumeric tokens longer than 3 chars,
default mode NLTK_EXTENSIONS. Correctness for all inputs matters more than this workload.

Compiler directives you may use: language_level=3, boundscheck=False, wraparound=False only where
indices are provably in range.

```python
{source}
```
"""


def main():
    src = (HERE / "build" / "porter_orig.py").read_text()
    src = src[: src.index("\ndef demo():")]  # drop the treebank demo (printing, corpus I/O)
    res = ClaudeCLIProvider(None).generate(SYSTEM, PROMPT.format(source=src), context={})
    m = re.search(r"```(?:cython|pyx|python)?\n(.*?)```", res.text, re.S)
    if not m:
        sys.exit("no code block in answer:\n" + res.text[:2000])
    (HERE / "build" / "porter_llm.pyx").write_text(m.group(1))
    meta = {"seconds": res.seconds, "cost_usd": res.cost_usd, "model": res.model}
    (HERE / "build" / "synth.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    main()
