"""Eligibility of Cython units: module-level functions and methods of module-level classes.

The Rust backend needs plain data (types). The Cython backend operates on Python objects, so
the analysis drops type restrictions and keeps what makes fallback and shadow execution sound:
**purity**. A unit (the root plus the same-class methods and module functions it calls) may

* read any attribute of ``self``, arguments or locals, call pure methods on any object
  (string/list/dict/set/regex/Counter queries), call bundled helpers, lambdas and local callables,
  build and mutate fresh local containers, use allow-listed pure stdlib functions
  (``math``, ``re``, ``itertools``, ``collections``, ...);
* not write to ``self``, arguments, globals or any shared object; not call methods of objects
  stored on ``self`` (their side effects are unknown); not let ``self`` escape; no I/O, imports,
  ``global``/``nonlocal``, generators, ``with``.

Dynamic checks back this up: the validator compares pickled arguments (including ``self``)
before and after every call, for the original and the candidate.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field

from . import rtypes
from .candidates import (
    ALLOWED_BUILTINS, EXCEPTIONS, MATH_ATTRS, MUTATING_METHODS, PURE_METHODS, ModuleFacts, _Checker, _has_cycle,
    module_facts, node_hash,
)
from .config import Settings, sha256, stable_json

BUILTINS = ALLOWED_BUILTINS | {"set", "frozenset", "isinstance", "map", "filter", "iter", "next", "hash", "repr",
                               "bytes", "callable", "issubclass", "format", "bin", "hex", "oct", "type"}
METHODS = PURE_METHODS | {
    # str
    "casefold", "center", "ljust", "rjust", "expandtabs", "format", "isascii", "isdecimal", "isnumeric",
    "isidentifier", "isprintable", "istitle", "removeprefix", "removesuffix", "rsplit", "rindex", "swapcase",
    "translate", "maketrans", "encode", "decode",
    # set / frozenset (non-mutating)
    "union", "intersection", "difference", "symmetric_difference", "issubset", "issuperset", "isdisjoint",
    # Counter / mapping queries
    "most_common", "elements", "total",
    # regex objects and match objects
    "match", "search", "fullmatch", "findall", "finditer", "sub", "subn", "group", "groups", "groupdict",
    "start", "end", "span",
    # numbers
    "bit_length", "bit_count", "is_integer", "conjugate", "hex", "as_integer_ratio",
}
PURE_MODULE_FUNCS = {
    "math": MATH_ATTRS | {"prod", "fsum", "comb", "perm", "factorial", "lgamma", "log1p", "expm1", "dist",
                          "degrees", "radians", "asin", "acos", "sinh", "cosh", "tanh", "modf", "frexp", "ldexp"},
    "re": {"compile", "sub", "subn", "split", "match", "search", "findall", "finditer", "fullmatch", "escape"},
    "itertools": {"chain", "islice", "combinations", "combinations_with_replacement", "permutations", "product",
                  "groupby", "accumulate", "zip_longest", "repeat", "count", "starmap", "pairwise", "tee",
                  "takewhile", "dropwhile", "compress", "filterfalse"},
    "collections": {"Counter", "defaultdict", "OrderedDict", "deque", "namedtuple"},
    "operator": None,  # every function of operator is pure
    "unicodedata": {"category", "normalize", "name", "decimal", "digit", "numeric", "bidirectional",
                    "combining", "east_asian_width", "mirrored", "lookup"},
    "string": set(),
    "six": {"ensure_str", "ensure_text", "ensure_binary"},
}
PURE_NAMES = {"Counter", "defaultdict", "OrderedDict", "deque", "Fraction", "chain", "islice", "groupby",
              "combinations", "permutations", "product", "accumulate", "zip_longest", "ensure_str"}
FORBIDDEN = (ast.Yield, ast.YieldFrom, ast.Await, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith, ast.AsyncFor,
             ast.Import, ast.ImportFrom, ast.ClassDef, ast.AsyncFunctionDef, ast.Match, ast.TryStar)


class _CyChecker(_Checker):
    """Purity checker for one function or method body (type-agnostic)."""

    def __init__(self, func, facts: ModuleFacts, consts: dict, self_name: str | None, methods: dict,
                 fresh_helpers: frozenset = frozenset(), is_helper: bool = False):
        self.self_name = self_name
        self.fresh_helpers = fresh_helpers  # module functions that always return a new object
        self.is_helper = is_helper          # helpers may mutate their parameters (checked at call sites)
        self.mutated_params: set[str] = set()
        self.methods = methods          # same-class methods (name -> FunctionDef), empty for functions
        self.method_deps: set[str] = set()
        self.warnings: list[str] = []
        self.used_objects: set[str] = set()
        super().__init__(func, facts, consts, set())
        for n in ast.walk(func):        # lambda / nested-function parameters and names are locals too
            if isinstance(n, (ast.Lambda, ast.FunctionDef)) and n is not func:
                for a in n.args.posonlyargs + n.args.args + n.args.kwonlyargs:
                    self.locals.add(a.arg)
                if isinstance(n, ast.FunctionDef):
                    self.locals.add(n.name)
        self.parents = {id(c): p for p in ast.walk(func) for c in ast.iter_child_nodes(p)}
        # Type annotations are not executed by the body: skip them.
        self.skip: set[int] = set()
        for n in ast.walk(func):
            anns = []
            if isinstance(n, ast.arg) and n.annotation is not None:
                anns.append(n.annotation)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.returns is not None:
                anns.append(n.returns)
            elif isinstance(n, ast.AnnAssign):
                anns.append(n.annotation)
            for a in anns:
                self.skip.update(id(x) for x in ast.walk(a))

    def run(self) -> None:
        f = self.f
        if f.decorator_list:
            self.reject("decorated function or method")
        a = f.args
        if a.vararg or a.kwarg or a.kwonlyargs:
            self.reject("uses *args/**kwargs/keyword-only arguments")
        if a.defaults and not all(isinstance(d, ast.Constant) for d in a.defaults):
            self.reject("non-constant default arguments")
        for node in ast.walk(f):
            if node is f or isinstance(node, (ast.arguments, ast.arg)) or id(node) in self.skip:
                continue
            if isinstance(node, ast.FunctionDef):  # nested function: a closure, like a lambda
                if node.decorator_list:
                    self.reject("decorated nested function", node)
                continue
            if isinstance(node, FORBIDDEN):
                self.reject(f"unsupported construct: {type(node).__name__}", node)
            elif isinstance(node, (ast.For, ast.While, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
                self.has_loop = True
            elif isinstance(node, ast.Call):
                self._check_call(node)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                self._check_name(node)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    for e in (t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t]):
                        if isinstance(e, (ast.Subscript, ast.Attribute)):
                            self._check_mutation_target(e, node)
            elif isinstance(node, ast.AugAssign):
                t = node.target
                if isinstance(t, (ast.Subscript, ast.Attribute)):
                    self._check_mutation_target(t, node)
                elif isinstance(t, ast.Name) and t.id in self.params and not isinstance(
                        node.value, (ast.Constant, ast.BinOp, ast.Name, ast.Call, ast.UnaryOp)):
                    self.reject(f"augmented assignment to parameter '{t.id}' (may mutate it in place)", node)
                elif isinstance(t, ast.Name) and t.id not in self.fresh and isinstance(
                        node.value, (ast.List, ast.ListComp, ast.Dict, ast.DictComp, ast.Set, ast.SetComp)):
                    self.reject(f"in-place extension of '{t.id}' (possible aliasing)", node)
            elif isinstance(node, ast.Delete):
                for t in node.targets:
                    if isinstance(t, (ast.Subscript, ast.Attribute)):
                        self._check_mutation_target(t, node)

    _FRESH_CTORS = {"set", "frozenset", "dict", "list", "tuple", "sorted", "bytearray", "Counter", "defaultdict",
                    "OrderedDict", "deque", "reversed", "enumerate", "zip", "range", "map", "filter"}

    def _is_fresh_expr(self, e: ast.AST) -> bool:
        if isinstance(e, (ast.Set, ast.SetComp, ast.GeneratorExp)):
            return True
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and (
                e.func.id in self._FRESH_CTORS or e.func.id in self.fresh_helpers):
            return True
        return super()._is_fresh_expr(e)

    def returns_fresh(self) -> bool:
        rets = [n.value for n in ast.walk(self.f) if isinstance(n, ast.Return)]
        return bool(rets) and all(r is not None and (self._is_fresh_expr(r) or
                                                     (isinstance(r, ast.Name) and r.id in self.fresh)) for r in rets)

    def _check_mutation_target(self, target: ast.AST, node: ast.AST):
        base = self._base_name(target)
        if self.is_helper and base in self.params and base != self.self_name:
            self.mutated_params.add(base)
            return
        super()._check_mutation_target(target, node)

    def helper_calls(self):
        """(callee name, [argument expressions]) for calls to module functions."""
        for n in ast.walk(self.f):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in self.deps:
                yield n.func.id, n.args, n

    def _check_call(self, node: ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name):
            name = fn.id
            if name in self.locals or name in self.params:
                if name != self.self_name and "calls a callable passed or bound as a value" not in self.warnings:
                    self.warnings.append("calls a callable passed or bound as a value")
            elif name in self.facts.functions and name not in BUILTINS:
                self.deps.add(name)
            elif name in BUILTINS or name in EXCEPTIONS:
                pass
            else:
                g = self.consts.get(name, {})
                if name in PURE_NAMES and g.get("kind") != "const":
                    pass
                else:
                    self.reject(f"call to unsupported function '{name}'", node)
        elif isinstance(fn, ast.Attribute):
            attr, recv = fn.attr, fn.value
            if self.self_name and isinstance(recv, ast.Name) and recv.id == self.self_name:
                if attr in self.methods:
                    self.method_deps.add(attr)
                else:
                    self.reject(f"calls self.{attr}(), an object or method outside this class's own methods", node)
                return
            if isinstance(recv, ast.Name) and recv.id not in self.locals and recv.id not in self.params:
                mod = self._module_of(recv.id)
                if mod is not None:
                    allowed = PURE_MODULE_FUNCS.get(mod, set())
                    if mod in self.facts.math_aliases or mod == "math":
                        allowed = PURE_MODULE_FUNCS["math"]
                    if allowed is None or attr in allowed:
                        return
                    self.reject(f"call to {recv.id}.{attr}() (not known to be pure)", node)
                    return
            if attr in METHODS:
                return
            if attr in MUTATING_METHODS:
                self._check_mutation_target(recv, node)
                return
            self.reject(f"unsupported method '.{attr}()'", node)
        elif isinstance(fn, (ast.Subscript, ast.Call, ast.Lambda)):
            if "calls a computed callable" not in self.warnings:
                self.warnings.append("calls a computed callable")
        else:
            self.reject("call of an unsupported callable expression", node)

    def _module_of(self, name: str) -> str | None:
        if name in self.facts.math_aliases:
            return "math"
        g = self.consts.get(name)
        if g and g.get("kind") == "module":
            mod = g.get("module", "")
            return mod if mod in PURE_MODULE_FUNCS else f"<{mod}>"
        return None

    def _check_name(self, node: ast.Name):
        n = node.id
        if self.self_name and n == self.self_name:
            p = self.parents.get(id(node))
            if not (isinstance(p, ast.Attribute) and p.value is node):
                self.reject("self escapes (used as a value, not only to read attributes)", node)
            return
        if n in self.params or n in self.locals or n in BUILTINS or n in EXCEPTIONS or n in self.facts.math_aliases:
            return
        if n in self.facts.functions:
            self.deps.add(n)
            return
        g = self.consts.get(n)
        if g is None:
            self.reject(f"reference to unknown global '{n}'", node)
            return
        if self.facts.assign_counts.get(n, 0) != 1 or n in self.facts.global_decls:
            if g.get("kind") != "module":
                self.reject(f"global '{n}' is not bound exactly once at module level", node)
                return
        if g.get("kind") == "const":
            self.used_consts.add(n)
        elif g.get("kind") in ("other", "module"):
            self.used_objects.add(n)
        elif g.get("kind") == "function":
            self.reject(f"reference to function '{n}' from another module", node)


@dataclass
class CyCandidate:
    fid: str
    file: str
    qualname: str
    kind: str                      # "function" | "method"
    module: str | None
    line: int
    params: list
    defaults: dict
    signature: list
    return_type: str
    path: str                      # "plain" (Rust-compatible signature) | "object"
    ncalls: int
    tottime: float
    cumtime: float
    eligible: bool = False
    reasons: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    deps: list = field(default_factory=list)          # module functions
    method_deps: list = field(default_factory=list)   # same-class methods
    constants: dict = field(default_factory=dict)
    context: str = ""
    source_hash: str = ""
    deps_hash: str = ""
    has_loop: bool = False
    est_saving_per_run: float = 0.0
    est_opt_cost: float = 0.0
    est_break_even_runs: float = float("inf")
    worth_it: bool = False

    @property
    def class_name(self) -> str | None:
        return self.qualname.split(".")[0] if self.kind == "method" else None

    def key_material(self) -> dict:
        return {"backend": "cython", "file": self.file, "qualname": self.qualname, "kind": self.kind,
                "source_hash": self.source_hash, "deps_hash": self.deps_hash, "constants": self.constants,
                "signature": self.signature, "return_type": self.return_type}

    def to_json(self) -> dict:
        d = asdict(self)
        if d["est_break_even_runs"] == float("inf"):
            d["est_break_even_runs"] = None
        return d


def _static_constants(facts: ModuleFacts) -> dict:
    """Module-level names bound once to a literal (helpers' globals the profile did not record).
    Their values are snapshotted like recorded constants and re-checked at install time."""
    from .rtypes import encode

    out = {}
    for node in facts.tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if facts.assign_counts.get(name, 0) != 1:
                continue
            try:
                v = ast.literal_eval(node.value)
                out[name] = {"kind": "const", "value": encode(v)}
            except Exception:  # noqa: BLE001 - not a literal or not encodable
                continue
    return out


def _fresh_helpers(facts: ModuleFacts, consts: dict) -> frozenset:
    """Module functions that return a new object on every path (fixpoint over helpers)."""
    out: set[str] = set()
    for _ in range(4):
        new = set()
        for name, fn in facts.functions.items():
            try:
                ch = _CyChecker(fn, facts, consts, None, {}, frozenset(out))
            except Exception:  # noqa: BLE001
                continue
            if ch.returns_fresh():
                new.add(name)
        if new == out:
            break
        out = new
    return frozenset(out)


def _find_class_method(facts: ModuleFacts, qual: str, line: int):
    parts = qual.split(".")
    if len(parts) != 2 or "<locals>" in qual:
        return None, None
    for node in facts.tree.body:
        if isinstance(node, ast.ClassDef) and node.name == parts[0]:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == parts[1]:
                    first = min([item.lineno] + [d.lineno for d in item.decorator_list])
                    if line in (item.lineno, first):
                        return node, item
    return None, None


def _stmt_source(facts: ModuleFacts, name: str) -> str | None:
    i = facts.stmt_index.get(name)
    if i is None:
        return None
    return ast.get_source_segment(facts.source, facts.tree.body[i])


def _imports_source(facts: ModuleFacts) -> str:
    out = []
    for node in facts.tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            out.append(ast.get_source_segment(facts.source, node) or "")
    return "\n".join(out)


def analyze_unit(row: dict, s: Settings, per_strategy_cost: float = 85.0,
                 file_globals: dict | None = None) -> CyCandidate:
    qual = row.get("qualname", row["name"])
    kind = "method" if "." in qual else "function"
    c = CyCandidate(fid=row["id"], file=row["file"], qualname=qual, kind=kind, module=row.get("module"),
                    line=row["line"], params=list(row.get("argnames", [])), defaults={}, signature=[],
                    return_type="Any", path="object", ncalls=row["ncalls"], tottime=row["tottime"],
                    cumtime=row["cumtime"])
    if "qualname" not in row:
        c.reasons.append("no runtime information recorded")
        return c
    if row.get("has_varargs"):
        c.reasons.append("uses *args/**kwargs")
        return c
    facts = module_facts(row["file"])
    if facts is None:
        c.reasons.append("source unavailable")
        return c
    cls = None
    if kind == "method":
        cls, fnode = _find_class_method(facts, qual, row["line"])
        if fnode is None:
            c.reasons.append("not a method of a module-level class")
            return c
        st = row.get("self_types") or {}
        exact = sum(n for t, n in st.items() if t == f"{row.get('module')}.{cls.name}" or
                    (row.get("module") in (None, "__main__") and t == f"__main__.{cls.name}"))
        if st and exact == 0:
            c.reasons.append(f"receivers are always subclasses of {cls.name} (the native path serves exact "
                             "instances only)")
        elif st and exact < sum(st.values()):
            c.warnings.append(f"{1 - exact / sum(st.values()):.0%} of receivers are subclasses: they keep the "
                              "original path")
    else:
        fnode = facts.functions.get(row["name"])
        if fnode is None or "<locals>" in qual or fnode.lineno != row["line"] and not fnode.decorator_list:
            c.reasons.append("definition not found at module level")
            return c
        if facts.assign_counts.get(fnode.name, 0) != 1:
            c.reasons.append("function name is rebound at module level")
    params = [a.arg for a in fnode.args.posonlyargs + fnode.args.args]
    c.params = params
    defs = fnode.args.defaults
    for p, d in zip(params[len(params) - len(defs):], defs):
        if isinstance(d, ast.Constant):
            c.defaults[p] = repr(d.value)

    # Signature: the most frequent observed one; non-plain types become "Any" (unguarded objects).
    sigs = row.get("signatures") or []
    if not sigs:
        c.reasons.append("no calls observed")
        return c
    sig = [t if rtypes.is_supported(t) else "Any" for t in sigs[0]["sig"]]
    if kind == "method":
        sig[0] = "Any"
    c.signature = sig
    rt = "?"
    for t in row.get("return_types", {}):
        rt = rtypes.unify(rt, t)
    c.return_type = rt if rt != "?" and rtypes.is_supported(rt, as_return=True) else "Any"
    c.path = "plain" if kind == "function" and "Any" not in sig and c.return_type != "Any" else "object"
    if not row.get("return_types"):
        c.reasons.append("no return observed")

    # Globals read by helpers are recorded on the helpers' own rows: merge every row of this file.
    consts = {**_static_constants(facts), **(file_globals or {}), **row.get("globals", {})}
    fresh_helpers = _fresh_helpers(facts, consts)
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)} if cls is not None else {}
    seen_m: dict[str, _CyChecker] = {}
    seen_f: dict[str, _CyChecker] = {}
    todo_m = [fnode.name] if kind == "method" else []
    todo_f = [] if kind == "method" else [fnode.name]
    while todo_m or todo_f:
        if todo_m:
            name = todo_m.pop()
            if name in seen_m:
                continue
            m = methods[name]
            sp = [a.arg for a in m.args.posonlyargs + m.args.args]
            chk = _CyChecker(m, facts, consts, sp[0] if sp else None, methods, fresh_helpers)
            chk.run()
            seen_m[name] = chk
            prefix = "" if name == fnode.name else f"in {name}(): "
            c.reasons += [prefix + r for r in chk.reasons]
            todo_m.extend(chk.method_deps)
            todo_f.extend(chk.deps)
        else:
            name = todo_f.pop()
            if name in seen_f:
                continue
            is_root = kind == "function" and name == fnode.name
            chk = _CyChecker(facts.functions[name], facts, consts, None, {}, fresh_helpers, is_helper=not is_root)
            chk.run()
            seen_f[name] = chk
            prefix = "" if (kind == "function" and name == fnode.name) else f"in {name}(): "
            c.reasons += [prefix + r for r in chk.reasons]
            if facts.assign_counts.get(name, 0) != 1:
                c.reasons.append(f"helper {name}() is rebound at module level")
            todo_f.extend(chk.deps)
    # Helpers may mutate a parameter only if every call site passes a fresh local of the caller
    # (or a parameter the caller, itself a helper, is allowed to mutate: checked transitively).
    changed = True
    while changed:
        changed = False
        for cname, ch in list(seen_m.items()) + list(seen_f.items()):
            for callee, args, node in ch.helper_calls():
                cal = seen_f.get(callee)
                if cal is None or not cal.mutated_params:
                    continue
                for i, p in enumerate(cal.params):
                    if p not in cal.mutated_params or i >= len(args):
                        continue
                    a = args[i]
                    if isinstance(a, ast.Name) and a.id in ch.fresh:
                        continue
                    if isinstance(a, ast.Name) and ch.is_helper and a.id in ch.params:
                        if a.id not in ch.mutated_params:
                            ch.mutated_params.add(a.id)
                            changed = True
                        continue
                    msg = f"in {cname}(): passes a possibly shared object to {callee}(), which mutates '{p}' (line {node.lineno})"
                    if msg not in c.reasons:
                        c.reasons.append(msg)
    graph = {**{f"m:{n}": {f"m:{d}" for d in ch.method_deps} | {f"f:{d}" for d in ch.deps} for n, ch in seen_m.items()},
             **{f"f:{n}": {f"f:{d}" for d in ch.deps} for n, ch in seen_f.items()}}
    if _has_cycle(graph):
        # Allowed (unlike Rust): the native code may reimplement it iteratively; the prompt forbids
        # unbounded native recursion, which could overflow the C stack instead of raising.
        c.warnings.append("recursive call graph in the original")
    checkers = list(seen_m.values()) + list(seen_f.values())
    c.warnings += sorted({w for ch in checkers for w in ch.warnings})
    c.has_loop = any(ch.has_loop for ch in checkers)
    c.deps = sorted(n for n in seen_f if not (kind == "function" and n == fnode.name))
    c.method_deps = sorted(n for n in seen_m if n != fnode.name)
    used_consts = set().union(*(ch.used_consts for ch in checkers)) if checkers else set()
    used_objs = set().union(*(ch.used_objects for ch in checkers)) if checkers else set()
    c.constants = {k: consts[k]["value"] for k in sorted(used_consts) if "value" in consts.get(k, {})}

    # Identity: methods are keyed by the whole class (any change in the class invalidates).
    root = cls if cls is not None else fnode
    c.source_hash = node_hash(root)
    c.deps_hash = sha256(stable_json({d: node_hash(facts.functions[d]) for d in c.deps}))[:16]

    # Context shown to the model: imports, module-level constants/objects used, helpers, class/function.
    parts = [_imports_source(facts)]
    for n in sorted(used_consts | used_objs):
        src = _stmt_source(facts, n)
        if src and len(src) < 4000:
            parts.append(src)
    for d in c.deps:
        parts.append(ast.get_source_segment(facts.source, facts.functions[d]) or "")
    parts.append(ast.get_source_segment(facts.source, root) or "")
    c.context = "\n\n".join(p for p in parts if p)
    c.eligible = not c.reasons
    estimate(c, s, per_strategy_cost)
    return c


def estimate(c: CyCandidate, s: Settings, per_strategy_cost: float) -> None:
    """Rough economics: the unit's inclusive time is native once installed (all callees are bundled
    or are builtins/pure stdlib calls, which stay in C)."""
    removable = c.cumtime if c.eligible else c.tottime
    est_speedup = 8.0 if c.has_loop else 1.5
    overhead = c.ncalls * 0.15e-6
    c.est_saving_per_run = max(0.0, removable * (1 - 1 / est_speedup) - overhead)
    c.est_opt_cost = per_strategy_cost
    if c.est_saving_per_run > 0:
        c.est_break_even_runs = c.est_opt_cost / c.est_saving_per_run
    c.worth_it = (c.eligible and c.est_saving_per_run >= s.min_exclusive_seconds
                  and s.expected_future_runs * c.est_saving_per_run > c.est_opt_cost)


def select_units(profile: dict, s: Settings, limit: int = 60, only: list | None = None,
                 per_strategy_cost: float = 85.0) -> list[CyCandidate]:
    """Analyse hot functions and methods; mark units subsumed by a selected outer unit."""
    total = profile.get("python_tottime", 0) + profile.get("native_tottime", 0)
    only = set(only or ())
    out, rows = [], {}
    fglobals: dict = {}
    for row in profile["functions"]:
        for k, v in (row.get("globals") or {}).items():
            fglobals.setdefault(row["file"], {}).setdefault(k, v)
    for i, row in enumerate(profile["functions"]):
        q = row.get("qualname") or row.get("name")
        wanted = q in only
        if not wanted and (i >= limit or (total and row["cumtime"] / total < s.min_exclusive_share
                                          and row["tottime"] / total < s.min_exclusive_share)):
            continue
        c = analyze_unit(row, s, per_strategy_cost, fglobals.get(row["file"]))
        rows[c.fid] = row
        out.append(c)
    out.sort(key=lambda c: (c.worth_it, c.eligible, c.cumtime), reverse=True)
    chosen: list[CyCandidate] = []
    for c in out:
        if not c.worth_it:
            continue
        name = c.qualname.split(".")[-1]
        callers = rows[c.fid].get("callers", [])

        def covers(x: CyCandidate) -> bool:
            if x.file != c.file:
                return False
            if c.kind == "method" and x.kind == "method" and x.class_name == c.class_name:
                return name in x.method_deps
            return c.kind == "function" and name in x.deps

        covering = [x for x in chosen if covers(x)]

        def covered_call(cl) -> bool:  # cl = [file, line, name, count]
            return any(cl[0] == x.file and (cl[2] == x.qualname.split(".")[-1] or cl[2] in x.method_deps + x.deps
                                            or cl[2].startswith("<")) for x in covering)

        n_all = sum(cl[3] for cl in callers) or 1
        n_cov = sum(cl[3] for cl in callers if covered_call(cl))
        # >= 99 % of calls come from inside a selected unit (cProfile attributes a few calls to
        # unrelated frames, e.g. threading.wait, when other threads run).
        if callers and covering and n_cov / n_all >= 0.99:
            c.worth_it = False
            c.warnings.append("subsumed by " + ", ".join(x.qualname for x in covering))
            continue
        chosen.append(c)
    return out
