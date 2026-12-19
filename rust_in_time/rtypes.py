"""Runtime type signatures, plain-data encoding and strict comparison.

Types are small trees rendered as strings, e.g. ``int``, ``list[float]``,
``dict[str, list[int]]``, ``tuple[int, str]``, ``int|None``. ``?`` is the
element type of an empty container (unifies with anything), ``Any`` means
"unsupported / heterogeneous".
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

SCALARS = ("int", "float", "bool", "str", "None")
_SCAN_LIMIT = 64  # elements inspected per container when inferring a type


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def type_of(v: Any, depth: int = 0) -> str:
    t = type(v)
    if t is int:
        return "int"
    if t is float:
        return "float"
    if t is bool:
        return "bool"
    if t is str:
        return "str"
    if v is None:
        return "None"
    if depth > 4:
        return "Any"
    if t is list:
        return f"list[{_elem_type(v, depth)}]"
    if t is tuple:
        if len(v) == 0 or len(v) > 5:
            return "Any"
        return "tuple[" + ", ".join(type_of(x, depth + 1) for x in v) + "]"
    if t is dict:
        if not v:
            return "dict[?, ?]"
        kt = vt = "?"
        for i, (k, x) in enumerate(v.items()):
            if i >= _SCAN_LIMIT:
                break
            kt = unify(kt, type_of(k, depth + 1))
            vt = unify(vt, type_of(x, depth + 1))
        return f"dict[{kt}, {vt}]"
    return "Any"


def _elem_type(seq, depth: int) -> str:
    et = "?"
    n = len(seq)
    if n <= _SCAN_LIMIT:
        idx = range(n)
    else:  # head + tail sample; full checking happens natively in the guard
        idx = list(range(_SCAN_LIMIT // 2)) + list(range(n - _SCAN_LIMIT // 2, n))
    for i in idx:
        et = unify(et, type_of(seq[i], depth + 1))
        if et == "Any":
            break
    return et


def unify(a: str, b: str) -> str:
    if a == b:
        return a
    if a == "?":
        return b
    if b == "?":
        return a
    if a == "Any" or b == "Any":
        return "Any"
    if a == "None":
        return b if b.endswith("|None") else f"{b}|None"
    if b == "None":
        return a if a.endswith("|None") else f"{a}|None"
    if a.endswith("|None") or b.endswith("|None"):
        u = unify(a.removesuffix("|None"), b.removesuffix("|None"))
        return "Any" if u == "Any" else f"{u}|None"
    pa, pb = parse(a), parse(b)
    if pa[0] == pb[0] and pa[0] in ("list", "dict", "tuple") and len(pa) == len(pb):
        if pa[0] == "tuple":
            if len(pa[1]) != len(pb[1]):
                return "Any"
            parts = [unify(render(x), render(y)) for x, y in zip(pa[1], pb[1])]
            return "Any" if "Any" in parts else "tuple[" + ", ".join(parts) + "]"
        parts = [unify(render(x), render(y)) for x, y in zip(pa[1:], pb[1:])]
        if "Any" in parts:
            return "Any"
        return f"{pa[0]}[" + ", ".join(parts) + "]"
    return "Any"


# ---------------------------------------------------------------------------
# Parsing / rendering
# ---------------------------------------------------------------------------

def parse(s: str) -> Any:
    """Parse a type string into a tree: ('int',), ('list', T), ('dict', K, V),
    ('tuple', [T...]), ('opt', T), ('?',), ('Any',)."""
    s = s.strip()
    if s.endswith("|None"):
        return ("opt", parse(s[: -len("|None")]))
    if "[" not in s:
        return (s,)
    head, rest = s.split("[", 1)
    assert rest.endswith("]"), s
    args = _split_top(rest[:-1])
    if head == "tuple":
        return ("tuple", [parse(a) for a in args])
    return (head, *[parse(a) for a in args])


def _split_top(s: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def render(t) -> str:
    k = t[0]
    if k == "opt":
        return render(t[1]) + "|None"
    if k == "tuple":
        return "tuple[" + ", ".join(render(x) for x in t[1]) + "]"
    if len(t) == 1:
        return k
    return f"{k}[" + ", ".join(render(x) for x in t[1:]) + "]"


def is_supported(s: str, *, as_return: bool = False) -> bool:
    try:
        return _supported(parse(s), as_return, key=False)
    except Exception:
        return False


def _supported(t, as_return: bool, key: bool) -> bool:
    k = t[0]
    if k in ("int", "bool", "str"):
        return True
    if k == "float":
        return not key  # f64 is not Hash
    if k == "None":
        return as_return
    if k in ("?", "Any"):
        return False
    if k == "opt":
        return not key and _supported(t[1], as_return, key)
    if k == "list":
        return not key and _supported(t[1], as_return, False)
    if k == "dict":
        return not key and _supported(t[1], as_return, True) and _supported(t[2], as_return, False)
    if k == "tuple":
        return 0 < len(t[1]) <= 5 and all(_supported(x, as_return, key) for x in t[1])
    return False


def rust_type(s: str) -> str:
    return _rust(parse(s))


def _rust(t) -> str:
    k = t[0]
    return {
        "int": "i64",
        "float": "f64",
        "bool": "bool",
        "str": "String",
        "None": "()",
    }.get(k) or {
        "list": lambda: f"Vec<{_rust(t[1])}>",
        "dict": lambda: f"IndexMap<{_rust(t[1])}, {_rust(t[2])}>",
        "tuple": lambda: "(" + ", ".join(_rust(x) for x in t[1]) + ("," if len(t[1]) == 1 else "") + ")",
        "opt": lambda: f"Option<{_rust(t[1])}>",
    }[k]()


def is_immutable_type(s: str) -> bool:
    t = parse(s)

    def imm(t) -> bool:
        if t[0] in SCALARS:
            return True
        if t[0] == "tuple":
            return all(imm(x) for x in t[1])
        if t[0] == "opt":
            return imm(t[1])
        return False

    return imm(t)


# ---------------------------------------------------------------------------
# Plain-data codec (inspectable JSON, no pickle)
# ---------------------------------------------------------------------------

def encode(v: Any):
    t = type(v)
    if v is None or t is bool or t is str:
        return v
    if t is int:
        return {"i": str(v)} if abs(v) > 2**53 else v
    if t is float:
        if math.isfinite(v):
            return {"f": v.hex()}  # exact
        return {"f": repr(v)}
    if t is list:
        return [encode(x) for x in v]
    if t is tuple:
        return {"t": [encode(x) for x in v]}
    if t is dict:
        return {"d": [[encode(k), encode(x)] for k, x in v.items()]}
    raise TypeError(f"not plain data: {t.__name__}")


def decode(v: Any):
    if isinstance(v, list):
        return [decode(x) for x in v]
    if isinstance(v, dict):
        if "i" in v:
            return int(v["i"])
        if "f" in v:
            s = v["f"]
            return float(s) if s in ("inf", "-inf", "nan") else float.fromhex(s)
        if "t" in v:
            return tuple(decode(x) for x in v["t"])
        if "d" in v:
            return {decode(k): decode(x) for k, x in v["d"]}
        raise ValueError(f"bad encoding {v!r}")
    return v


def plain_size(v: Any, limit: int) -> int:
    """Count elements of a plain-data value; returns > limit early, or -1 if not plain."""
    stack, n = [v], 0
    while stack:
        x = stack.pop()
        t = type(x)
        n += 1
        if n > limit:
            return n
        if t in (int, float, bool, str) or x is None:
            continue
        if t in (list, tuple):
            stack.extend(x)
        elif t is dict:
            for k, y in x.items():
                stack.append(k)
                stack.append(y)
        else:
            return -1
    return n


# ---------------------------------------------------------------------------
# Strict comparison (also used by shadow execution)
# ---------------------------------------------------------------------------

def strict_equal(a: Any, b: Any) -> bool:
    """Equality that is sensitive to exact types, float sign/NaN and dict order."""
    ta = type(a)
    if ta is not type(b):
        return False
    if ta is float:
        if a != a:
            return b != b
        return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)
    if ta in (list, tuple):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b))
    if ta is dict:
        if len(a) != len(b):
            return False
        return all(strict_equal(ka, kb) and strict_equal(va, vb)
                   for (ka, va), (kb, vb) in zip(a.items(), b.items()))
    if isinstance(a, Fraction):
        # Compare the parts, not the values: subclasses may keep an unreduced form and expose it
        # (NLTK's Fraction with _normalize=False returns 2/4 as numerator 2, denominator 4), and
        # their __eq__ can be wrong (that same class says 2/4 != 2/4).
        return (a.numerator == b.numerator and a.denominator == b.denominator
                and strict_equal(getattr(a, "__dict__", {}), getattr(b, "__dict__", {})))
    return a == b
