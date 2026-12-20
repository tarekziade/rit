# Python improvements found by RiT

No function of the project itself has an active RiT optimisation to review.

## Improvements to propose upstream

Changes to libraries and the standard library, for their maintainers: RiT never writes them into an installed package. Run the library's own test suite on a change before proposing it.

1 hot functions of installed packages reviewed: 0 with a faster pure-Python version, 0 correct but not faster, 1 where only compilation helps, 0 without a correct suggestion. Model cost $0.10.

Each suggestion agreed with the original on every recorded input, on edge values and on Hypothesis-generated inputs (same result, same exception type, same effect on arguments), and was timed under CPython on the recorded inputs. That is testing, not proof: review each diff before applying it.

### No Python change suggested

- `SequenceMatcher.find_longest_match` (difflib.py): only compilation helps: The native version's only structural change replaces the `j2len` dicts with flat arrays indexed by `j - blo`, which is the same O(matches) algorithm, and in CPython list indexing with explicit resets is no cheaper than `dict.get` with fresh dicts, so the 3.9x comes from typed C loops and avoiding integer boxing.

## Upstream bottlenecks (third-party code)

Hot functions in installed packages and the standard library. `rit suggest` does not rewrite them (no model call, no patch against `.venv/` or `site-packages`): RiT's native hot-swapping serves them in place, and an algorithmic fix belongs upstream.

| function | file | Python self time | RiT |
|---|---|---|---|
| `Random.choices` | `random.py` | 0.629 s (31%) | rejected: uses *args/**kwargs/keyword-only arguments |
| `SequenceMatcher.get_matching_blocks` | `difflib.py` | 0.568 s (28%) | rejected: mutates 'self', which may alias an argument or shared object (line 489) |
| `SequenceMatcher.__chain_b` | `difflib.py` | 0.274 s (14%) | rejected: mutates 'self', which may alias an argument or shared object (line 278) |
| `unified_diff` | `difflib.py` | 0.085 s (4%) | rejected: no runtime information recorded |
| `get_grouped_opcodes` | `difflib.py` | 0.035 s (2%) | rejected: no runtime information recorded |
| `SequenceMatcher.get_opcodes` | `difflib.py` | 0.027 s (1%) | rejected: mutates 'self', which may alias an argument or shared object (line 524) |
| `SequenceMatcher.find_longest_match` | `difflib.py` | - | served natively by RiT (3.9×, cython) |

