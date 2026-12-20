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
import os
from dataclasses import asdict, dataclass, field

from . import rtypes
from .candidates import (
    ALLOWED_BUILTINS, EXCEPTIONS, MATH_ATTRS, MUTATING_METHODS, PURE_METHODS, ModuleFacts, _Checker, _has_cycle,
    OTHER_THREAD, busy_time, module_facts, node_hash,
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
# Mutators beyond the Rust backend's list/dict ones (sets, deques, dicts): allowed only on fresh locals.
CY_MUTATING_METHODS = MUTATING_METHODS | {
    "add", "discard", "difference_update", "intersection_update", "symmetric_difference_update",
    "appendleft", "extendleft", "popleft", "rotate", "popitem",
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
                 fresh_helpers: frozenset = frozenset(), is_helper: bool = False, imported: dict | None = None,
                 static: bool = False, none_params: frozenset = frozenset(), stored: frozenset = frozenset(),
                 allow_varargs: bool = False):
        self.self_name = self_name
        self.stored = stored                # self.<attr> holding a known function (identity-guarded)
        self.used_stored: set[str] = set()
        self.allow_varargs = allow_varargs  # *args of a stored function: an immutable tuple
        self.imported = imported or {}      # alias -> module-level function of another module (bundled)
        self.static = static                # a @staticmethod of the class (no receiver)
        self.fresh_helpers = fresh_helpers  # module functions that always return a new object
        self.is_helper = is_helper          # helpers may mutate their parameters (checked at call sites)
        self.mutated_params: set[str] = set()
        self.methods = methods          # same-class methods (name -> FunctionDef), empty for functions
        self.method_deps: set[str] = set()
        self.warnings: list[str] = []
        self.used_objects: set[str] = set()
        super().__init__(func, facts, consts, set())
        if allow_varargs and func.args.vararg is not None:
            self.params.append(func.args.vararg.arg)
        for n in ast.walk(func):        # lambda / nested-function parameters and names are locals too
            if isinstance(n, (ast.Lambda, ast.FunctionDef)) and n is not func:
                for a in n.args.posonlyargs + n.args.args + n.args.kwonlyargs:
                    self.locals.add(a.arg)
                if isinstance(n, ast.FunctionDef):
                    self.locals.add(n.name)
        self.parents = {id(c): p for p in ast.walk(func) for c in ast.iter_child_nodes(p)}
        # Type annotations are not executed by the body: skip them.
        self.skip: set[int] = set()
        if static:
            for d in func.decorator_list:
                self.skip.update(id(x) for x in ast.walk(d))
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
        # Parameters the dispatcher's guard requires to be None: branches that only run when they are
        # not None are dead in the native version (a non-None call falls back to Python), so what they
        # do is not analysed.
        # Likewise for a module constant recorded as None (``numpy = None`` when the import failed):
        # its value is snapshotted and re-checked at install, so ``if numpy:`` never runs.
        none_globals = {k for k, g in consts.items() if g.get("kind") == "const" and "value" in g
                        and g["value"] is None and k not in self.params and k not in self.locals}
        none_params = frozenset(none_params) | frozenset(none_globals)
        for n in ast.walk(func):
            if isinstance(n, ast.If):
                dead = self._dead_branch(n.test, none_params)
                if dead is not None:
                    for st in (n.body if dead else n.orelse):
                        self.skip.update(id(x) for x in ast.walk(st))
        if self.skip:
            self.fresh = self._fresh_names()  # bindings in dead branches do not count

    def run(self) -> None:
        f = self.f
        is_static = self.static and len(f.decorator_list) == 1 and isinstance(f.decorator_list[0], ast.Name) \
            and f.decorator_list[0].id == "staticmethod"
        if f.decorator_list and not is_static:
            self.reject("decorated function or method")
        a = f.args
        if a.kwarg or a.kwonlyargs or (a.vararg and not self.allow_varargs):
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
            if (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and self.self_name
                    and isinstance(node.value, ast.Name) and node.value.id == self.self_name
                    and node.attr in self.methods):
                p = self.parents.get(id(node))
                if not (isinstance(p, ast.Call) and p.func is node):
                    # Bound method used as a value (``map(self.filter, xs)``): the unit calls it, so
                    # it is checked and bundled like a direct ``self.filter(x)`` call.
                    self.method_deps.add(node.attr)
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

    @staticmethod
    def _dead_branch(test: ast.expr, none_params: frozenset) -> bool | None:
        """True: the body is dead when the params in ``none_params`` are None; False: the else
        branch is dead; None: neither is known to be."""
        neg = False
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            test, neg = test.operand, True
        if isinstance(test, ast.Name) and test.id in none_params:
            return not neg                       # `if p:` never runs; `if not p:` always does
        if (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.left, ast.Name)
                and test.left.id in none_params and isinstance(test.comparators[0], ast.Constant)
                and test.comparators[0].value is None and isinstance(test.ops[0], (ast.Is, ast.IsNot))):
            return isinstance(test.ops[0], ast.IsNot) != neg
        return None

    _FRESH_CTORS = {"set", "frozenset", "dict", "list", "tuple", "sorted", "bytearray", "Counter", "defaultdict",
                    "OrderedDict", "deque", "reversed", "enumerate", "zip", "range", "map", "filter"}

    def _is_fresh_expr(self, e: ast.AST) -> bool:
        if isinstance(e, (ast.Set, ast.SetComp, ast.GeneratorExp)):
            return True
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and (
                e.func.id in self._FRESH_CTORS or e.func.id in self.fresh_helpers):
            return True
        if (isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id not in self.params
                and e.func.id not in self.locals and self.consts.get(e.func.id, {}).get("kind") == "namedtuple"):
            return True  # a namedtuple class builds a new tuple
        if self._is_dict_fromkeys(e):
            return True
        if (isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr in self._FRESH_CTORS
                and isinstance(e.func.value, ast.Name) and e.func.value.id not in self.params
                and e.func.value.id not in self.locals and self._module_of(e.func.value.id) == "collections"):
            return True  # collections.Counter(), collections.deque(), ...
        return super()._is_fresh_expr(e)

    def _is_dict_fromkeys(self, e: ast.AST) -> bool:
        return (isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr == "fromkeys"
                and isinstance(e.func.value, ast.Name) and e.func.value.id == "dict"
                and "dict" not in self.params and "dict" not in self.locals and "dict" not in self.consts)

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
            elif name in self.imported:
                self.deps.add(name)
            elif name in BUILTINS or name in EXCEPTIONS:
                pass
            else:
                g = self.consts.get(name, {})
                if name in PURE_NAMES and g.get("kind") != "const":
                    pass
                elif g.get("kind") == "namedtuple" and self.facts.assign_counts.get(name, 0) == 1:
                    self.used_objects.add(name)
                else:
                    self.reject(f"call to unsupported function '{name}'", node)
        elif isinstance(fn, ast.Attribute):
            attr, recv = fn.attr, fn.value
            if self._is_dict_fromkeys(node):
                return
            if self.self_name and isinstance(recv, ast.Name) and recv.id == self.self_name:
                if attr in self.methods:
                    self.method_deps.add(attr)
                elif attr in self.stored:
                    self.used_stored.add(attr)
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
            if attr in CY_MUTATING_METHODS:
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
        if n in self.facts.functions or n in self.imported:
            self.deps.add(n)
            return
        g = self.consts.get(n)
        if g is None:
            self.reject(f"reference to unknown global '{n}'", node)
            return
        if self.facts.assign_counts.get(n, 0) != 1 or n in self.facts.global_decls:
            # Several module-level bindings (``try: import numpy`` / ``except ImportError: numpy =
            # None``) are fine for a constant: its final value is snapshotted and re-checked at
            # install. A function rebinding it (``global``) is not.
            if g.get("kind") != "module" and (g.get("kind") != "const" or n in self.facts.global_decls):
                self.reject(f"global '{n}' is not bound exactly once at module level", node)
                return
        if g.get("kind") == "const":
            self.used_consts.add(n)
        elif g.get("kind") in ("other", "module", "namedtuple"):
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
    specialized_from: str = ""    # "Base.method" when specialised for an observed subclass
    layers: list = field(default_factory=list)       # other MRO classes of a specialisation
    external: list = field(default_factory=list)     # other modules whose functions are bundled
    bindings: list = field(default_factory=list)     # import bindings of those functions
    stored: list = field(default_factory=list)       # functions stored on self, identity-guarded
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
                "signature": self.signature, "return_type": self.return_type,
                **({"specialized_from": self.specialized_from, "layers": self.layers} if self.layers else {}),
                **({"external": self.external, "bindings": self.bindings} if self.bindings else {}),
                **({"stored": self.stored} if self.stored else {})}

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


def _fresh_helpers(facts: ModuleFacts, consts: dict, seed: frozenset = frozenset()) -> frozenset:
    """Module functions that return a new object on every path (fixpoint over helpers). ``seed``:
    names known fresh already (imported helpers of other modules)."""
    out: set[str] = set(seed)
    for _ in range(4):
        new = set(seed)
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


def _imported_functions(lf: ModuleFacts, module: str | None, consts: dict) -> dict:
    """alias -> (facts, function name, module) for module-level functions of other Python modules
    bound once in ``lf`` by an import: from the profile's record of the bound value (its code's
    file), else, for relative imports, from the package layout."""
    from pathlib import Path

    cand: dict = {}
    for alias, g in consts.items():
        q = g.get("qualname", "")
        if g.get("kind") == "function" and g.get("file") and q and "." not in q and "<" not in q:
            cand[alias] = (g["file"], q, g.get("module"))
    for node in lf.tree.body:
        if not (isinstance(node, ast.ImportFrom) and node.level > 0 and module and module != "__main__"):
            continue
        here = Path(lf.path)
        pkg = module.split(".") if here.name == "__init__.py" else module.split(".")[:-1]
        if node.level - 1 > len(pkg):
            continue
        pkg = pkg[:len(pkg) - (node.level - 1)]
        base = here.parent
        for _ in range(node.level - 1):
            base = base.parent
        sub = node.module.split(".") if node.module else []
        target = base.joinpath(*sub) if sub else base
        f = target.with_suffix(".py") if sub and target.with_suffix(".py").exists() else target / "__init__.py"
        for a in node.names:
            cand.setdefault(a.asname or a.name, (str(f), a.name, ".".join(pkg + sub)))
    out = {}
    for alias, (f, name, mod) in cand.items():
        if lf.assign_counts.get(alias, 0) != 1 or alias in lf.functions or not f.endswith(".py"):
            continue
        tf = module_facts(f)
        if tf is None or name not in tf.functions or tf.assign_counts.get(name, 0) != 1:
            continue
        if os.path.realpath(tf.path) == os.path.realpath(lf.path):
            continue
        out[alias] = (tf, name, mod)
    return out


def _imports_source(facts: ModuleFacts) -> str:
    out = []
    for node in facts.tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            out.append(ast.get_source_segment(facts.source, node) or "")
    return "\n".join(out)


def _module_class(facts: ModuleFacts, qual: str):
    """The module-level class ``qual`` (bound once), else None."""
    if "." in qual or "<" in qual or facts.assign_counts.get(qual, 0) != 1:
        return None
    return next((n for n in facts.tree.body if isinstance(n, ast.ClassDef) and n.name == qual), None)


def _class_bindings(cls: ast.ClassDef) -> dict:
    """Names bound in a class body -> the binding node (FunctionDef or the statement)."""
    out: dict = {}
    for item in cls.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[item.name] = item
        elif isinstance(item, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for t in (item.targets if isinstance(item, ast.Assign) else [item.target]):
                for n in _bound_names(t):
                    out[n] = item
    return out


def _bound_names(target: ast.expr):
    """Names an assignment target binds: ``f.__doc__ = ...`` or ``d[k] = ...`` bind none."""
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for e in target.elts:
            yield from _bound_names(e)
    elif isinstance(target, ast.Starred):
        yield from _bound_names(target.value)


@dataclass
class _Layer:
    facts: ModuleFacts
    cls: ast.ClassDef
    module: str


def _receiver_layers(row: dict, receiver: str, c: "CyCandidate"):
    """The observed receiver class's MRO as statically analysable layers, or None (reason added)."""
    mro = (row.get("self_mro") or {}).get(receiver)
    if not mro:
        c.reasons.append(f"no MRO recorded for receiver {receiver}")
        return None
    layers = []
    for mod, q, f in mro:
        lf = module_facts(f) if f and f.endswith(".py") else None
        node = _module_class(lf, q) if lf is not None else None
        if node is None:
            c.reasons.append(f"class {mod}.{q} in the MRO of {receiver} is not a module-level Python class")
            return None
        layers.append(_Layer(lf, node, mod))
    return layers


def _norm_module(mod: str | None) -> str:
    return "__main__" if mod in (None, "__main__") else mod


def _stored_node(sf: ModuleFacts, qual: str, line: int):
    if "." in qual:
        return _find_class_method(sf, qual, line)[1]
    node = sf.functions.get(qual)
    return node if node is not None and line in [node.lineno] + [d.lineno for d in node.decorator_list] else None


def resolve_stored(stored: list) -> tuple[dict, str | None]:
    """At install/validation time: attribute -> the live function each stored-function record names,
    or a problem when it cannot be found or its source changed since optimisation."""
    import importlib
    import types

    out = {}
    for x in stored:
        try:
            obj = importlib.import_module(x["module"])
            for part in x["qualname"].split("."):
                obj = getattr(obj, part)  # a staticmethod resolves to its function
        except Exception as e:  # noqa: BLE001
            return {}, f"cannot resolve {x['module']}.{x['qualname']}: {e}"
        if not isinstance(obj, types.FunctionType) or \
                os.path.realpath(obj.__code__.co_filename) != os.path.realpath(x["file"]):
            return {}, f"{x['module']}.{x['qualname']} is no longer the analysed function"
        sf = module_facts(x["file"])
        node = _stored_node(sf, x["qualname"], x["line"]) if sf is not None else None
        if node is None or node_hash(node) != x["source_hash"]:
            return {}, f"{x['qualname']} changed since optimisation"
        out[x["attr"]] = obj
    return out, None


def _check_stored(attr: str, desc: str, ctx) -> tuple:
    """A function stored on self, as recorded (``module|qualname|line|file``): (problem, cache entry,
    context chunk). Only a self-contained function qualifies: a module-level function or a
    staticmethod, that calls nothing but builtins and reads no globals."""
    try:
        module, qual, line, path = desc.split("|", 3)
        line = int(line)
    except ValueError:
        return "unreadable record", None, None
    sf = module_facts(path)
    if sf is None:
        return f"source of {qual} unavailable", None, None
    node = _stored_node(sf, qual, line)
    if node is None:
        return f"{qual} not found at module or class level", None, None
    if node.decorator_list and not (len(node.decorator_list) == 1 and isinstance(node.decorator_list[0], ast.Name)
                                    and node.decorator_list[0].id == "staticmethod"):
        return f"{qual} is decorated", None, None
    lf, cs, fresh, imps = ctx(sf)
    chk = _CyChecker(node, lf, cs, None, {}, fresh, imported=imps, static=True, allow_varargs=True)
    chk.run()
    if chk.reasons:
        return f"in {qual}(): {chk.reasons[0]}", None, None
    if chk.deps or chk.method_deps or chk.used_consts or chk.used_objects:
        return f"{qual}() calls other functions or reads globals", None, None
    entry = {"attr": attr, "module": module, "qualname": qual, "line": line, "file": path,
             "source_hash": node_hash(node)}
    chunk = (f"# ---- self.{attr} ----\n# rit_impl is called only when `self.{attr}` is this function "
             f"({module}.{qual}); calling it or inlining what it does are both fine.\n"
             + (ast.get_source_segment(sf.source, node) or ""))
    return None, entry, chunk


def merged_signature(sigs: list) -> list | None:
    """The observed signatures merged position by position ("Any" where they differ), or None when
    that is the first signature itself or the arities differ."""
    rows = [x["sig"] for x in sigs]
    if len({len(r) for r in rows}) != 1:
        return None
    merged = [r0 if all(r[i] == r0 for r in rows) else "Any" for i, r0 in enumerate(rows[0])]
    return None if merged == rows[0] else merged


def analyze_unit(row: dict, s: Settings, per_strategy_cost: float = 45.0,
                 file_globals: dict | None = None, receiver: str | None = None) -> CyCandidate:
    """Analyse one function or method. ``file_globals``: realpath -> recorded globals of that file.

    ``receiver``: for a method mostly called on subclasses, the observed subclass to specialise
    for. Its ``self.<name>`` calls then resolve through the subclass's MRO (overrides included),
    the unit is keyed by every class of that MRO, and it is installed on the subclass with an
    exact ``type(self) is Subclass`` guard."""
    file_globals = file_globals or {}
    qual = row.get("qualname", row["name"])
    kind = "method" if "." in qual else "function"
    # Several observed signatures: one native for all of them, with "Any" where they differ, if the
    # code stays pure with every branch live; otherwise the most frequent signature alone.
    sigs = row.get("signatures") or []
    if len(sigs) > 1 and not row.get("_rit_one_sig"):
        merged = merged_signature(sigs)
        if merged is not None:
            mrow = {**row, "_rit_one_sig": True,
                    "signatures": [{"sig": merged, "count": sum(x.get("count", 0) for x in sigs)}]}
            mc = analyze_unit(mrow, s, per_strategy_cost, file_globals, receiver)
            if mc.eligible:
                return mc
        row = {**row, "_rit_one_sig": True}
    c = CyCandidate(fid=row["id"], file=row["file"], qualname=qual, kind=kind, module=row.get("module"),
                    line=row["line"], params=list(row.get("argnames", [])), defaults={}, signature=[],
                    return_type="Any", path="object", ncalls=row["ncalls"], tottime=row["tottime"],
                    cumtime=row["cumtime"])
    if "qualname" not in row:
        c.reasons.append("no runtime information recorded")
        return c
    if row.get("other_thread_calls"):
        c.reasons.append(OTHER_THREAD)
        return c
    if row.get("has_varargs"):
        c.reasons.append("uses *args/**kwargs")
        return c
    facts = module_facts(row["file"])
    if facts is None:
        c.reasons.append("source unavailable")
        return c

    def consts_of(lf: ModuleFacts) -> dict:
        own = os.path.realpath(lf.path) == os.path.realpath(row["file"])
        return {**_static_constants(lf), **file_globals.get(os.path.realpath(lf.path), {}),
                **(row.get("globals", {}) if own else {})}

    cls = None
    layers: list[_Layer] = []
    if kind == "method":
        cls, fnode = _find_class_method(facts, qual, row["line"])
        if fnode is None:
            c.reasons.append("not a method of a module-level class")
            return c
        st = row.get("self_types") or {}
        own_name = f"{_norm_module(row.get('module'))}.{cls.name}"
        total = sum(st.values())
        exact = sum(n for t, n in st.items() if t == own_name)
        if receiver is not None:
            layers = _receiver_layers(row, receiver, c)
            if layers is None:
                return c
            # The receiver must resolve the root method to this very definition.
            first = next((i for i, ly in enumerate(layers) if fnode.name in _class_bindings(ly.cls)), None)
            if first is None or layers[first].cls is not cls or os.path.realpath(layers[first].facts.path) != \
                    os.path.realpath(row["file"]):
                c.reasons.append(f"{receiver} does not inherit {qual} (overridden)")
                return c
            share = st.get(receiver, 0) / total if total else 0
            c.specialized_from = qual
            c.qualname = f"{layers[0].cls.name}.{fnode.name}"
            c.file, c.module = layers[0].facts.path, layers[0].module
            if share < 1:
                c.warnings.append(f"specialised for {receiver} ({share:.0%} of receivers); other receivers keep "
                                  "the original path")
        else:
            layers = [_Layer(facts, cls, _norm_module(row.get("module")))]
            if st and exact == 0:
                c.reasons.append(f"receivers are always subclasses of {cls.name} (see the per-subclass units)")
            elif st and exact < total:
                c.warnings.append(f"{1 - exact / total:.0%} of receivers are subclasses: they keep the "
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
    # None stays None: the guard checks `is None`, which lets the analysis skip `if p:` branches.
    sig = [t if rtypes.is_supported(t) or t == "None" else "Any" for t in sigs[0]["sig"]]
    if kind == "method":
        sig[0] = "Any"
    c.signature = sig
    rt = "?"
    for t in row.get("return_types", {}):
        rt = rtypes.unify(rt, t)
    c.return_type = rt if rt != "?" and rtypes.is_supported(rt, as_return=True) else "Any"
    c.path = ("plain" if kind == "function" and "Any" not in sig and "None" not in sig and c.return_type != "Any"
              else "object")
    if not row.get("return_types"):
        c.reasons.append("no return observed")

    # Per-module context: constants (globals read by helpers are recorded on the helpers' own rows,
    # hence the per-file merge) and fresh-returning helpers.
    # Functions imported from other modules (``from m import f``) are bundled like local helpers.
    mctx: dict[str, tuple] = {}
    modnames: dict[str, str] = {os.path.realpath(row["file"]): _norm_module(row.get("module"))}
    for ly in layers:
        modnames.setdefault(os.path.realpath(ly.facts.path), ly.module)

    def ctx(lf: ModuleFacts):
        """(facts, constants, fresh helper names, imported helpers alias -> (facts, name, module))."""
        k = os.path.realpath(lf.path)
        if k not in mctx:
            cs = consts_of(lf)
            imps = _imported_functions(lf, modnames.get(k), cs)
            mctx[k] = (lf, cs, frozenset(), imps)  # provisional, for import cycles
            for tf, _, mod in imps.values():
                modnames.setdefault(os.path.realpath(tf.path), mod)
            seed = frozenset(a for a, (tf, name, _) in imps.items() if name in ctx(tf)[2])
            mctx[k] = (lf, cs, _fresh_helpers(lf, cs, seed), imps)
        return mctx[k]

    def resolve(lf: ModuleFacts, name: str) -> tuple:
        if name in lf.functions:
            return lf, name
        tf, real, _ = ctx(lf)[3][name]
        return tf, real

    # Methods resolve through the layers in MRO order; a name first bound to a non-function
    # (class attribute, staticmethod(...)) is not a callable method of the unit.
    methods: dict = {}       # name -> (layer index, FunctionDef)
    shadowed: set = set()
    for i, ly in enumerate(layers):
        for name, b in _class_bindings(ly.cls).items():
            if name in methods or name in shadowed:
                continue
            if isinstance(b, ast.FunctionDef):
                methods[name] = (i, b)
            else:
                shadowed.add(name)
    mnodes = {n: m for n, (_, m) in methods.items()}
    # Attributes that mostly held the same plain function (``self.test_func = test_func or
    # self._ident``): the dispatcher checks its identity, other values take the original path.
    stored_kinds = {}
    if kind == "method":
        for attr, kinds in (row.get("self_attrs") or {}).items():
            top, n = max(kinds.items(), key=lambda kv: kv[1])
            if top.startswith("func:") and n >= 0.8 * sum(kinds.values()) and attr not in methods:
                stored_kinds[attr] = top[5:]
    seen_m: dict[str, _CyChecker] = {}
    seen_f: dict[tuple, _CyChecker] = {}   # (realpath, name)
    root_key = (os.path.realpath(row["file"]), fnode.name)
    todo_m = [fnode.name] if kind == "method" else []
    todo_f = [] if kind == "method" else [(facts, fnode.name)]
    while todo_m or todo_f:
        if todo_m:
            name = todo_m.pop()
            if name in seen_m:
                continue
            if name not in methods:  # rebound in the class body after its def
                c.reasons.append(f"{name}() is rebound in the class body")
                continue
            li, m = methods[name]
            lf, cs, fresh, imps = ctx(layers[li].facts)
            sp = [a.arg for a in m.args.posonlyargs + m.args.args]
            static = any(isinstance(d, ast.Name) and d.id == "staticmethod" for d in m.decorator_list)
            if static and name == fnode.name:
                c.reasons.append("a staticmethod (served inside the methods that call it)")
            chk = _CyChecker(m, lf, cs, None if static else (sp[0] if sp else None), mnodes, fresh,
                             imported=imps, static=static, stored=frozenset(stored_kinds))
            chk.run()
            seen_m[name] = chk
            prefix = "" if name == fnode.name else f"in {name}(): "
            c.reasons += [prefix + r for r in chk.reasons]
            todo_m.extend(chk.method_deps)
            todo_f.extend(resolve(lf, d) for d in chk.deps)
        else:
            lf, name = todo_f.pop()
            key = (os.path.realpath(lf.path), name)
            if key in seen_f:
                continue
            _, cs, fresh, imps = ctx(lf)
            is_root = kind == "function" and key == root_key
            nones = frozenset(p for p, t in zip(params, sig) if t == "None") if is_root else frozenset()
            chk = _CyChecker(lf.functions[name], lf, cs, None, {}, fresh, is_helper=not is_root, imported=imps,
                             none_params=nones)
            chk.run()
            seen_f[key] = chk
            prefix = "" if is_root else f"in {name}(): "
            c.reasons += [prefix + r for r in chk.reasons]
            if lf.assign_counts.get(name, 0) != 1:
                c.reasons.append(f"helper {name}() is rebound at module level")
            todo_f.extend(resolve(lf, d) for d in chk.deps)

    stored_chunks = []
    for attr in sorted(set().union(*(ch.used_stored for ch in seen_m.values())) if seen_m else ()):
        problem, entry, chunk = _check_stored(attr, stored_kinds[attr], ctx)
        if problem:
            c.reasons.append(f"self.{attr}: {problem}")
        else:
            c.stored.append(entry)
            stored_chunks.append(chunk)

    def fkey(ch: _CyChecker, callee: str) -> tuple:
        tf, real = resolve(ch.facts, callee)
        return (os.path.realpath(tf.path), real)

    # Helpers may mutate a parameter only if every call site passes a fresh local of the caller
    # (or a parameter the caller, itself a helper, is allowed to mutate: checked transitively).
    changed = True
    while changed:
        changed = False
        for cname, ch in [(n, x) for n, x in seen_m.items()] + [(k[1], x) for k, x in seen_f.items()]:
            for callee, args, node in ch.helper_calls():
                cal = seen_f.get(fkey(ch, callee))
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
    graph = {**{f"m:{n}": {f"m:{d}" for d in ch.method_deps} | {f"f:{fkey(ch, d)}" for d in ch.deps}
                for n, ch in seen_m.items()},
             **{f"f:{k}": {f"f:{fkey(ch, d)}" for d in ch.deps} for k, ch in seen_f.items()}}
    if _has_cycle(graph):
        # Allowed (unlike Rust): the native code may reimplement it iteratively; the prompt forbids
        # unbounded native recursion, which could overflow the C stack instead of raising.
        c.warnings.append("recursive call graph in the original")
    checkers = list(seen_m.values()) + list(seen_f.values())
    c.warnings += sorted({w for ch in checkers for w in ch.warnings})
    c.has_loop = any(ch.has_loop for ch in checkers)
    c.method_deps = sorted(n for n in seen_m if n != fnode.name)

    def per_file(path: str):
        """(helper names, used constants, used objects) of the unit's code in one module."""
        rp = os.path.realpath(path)
        chs = [ch for ch in checkers if os.path.realpath(ch.facts.path) == rp]
        helpers = sorted(k[1] for k in seen_f if k[0] == rp and k != root_key)
        uc = set().union(*(ch.used_consts for ch in chs)) if chs else set()
        uo = set().union(*(ch.used_objects for ch in chs)) if chs else set()
        return helpers, uc, uo

    def deps_hash(lf: ModuleFacts, helpers: list) -> str:
        return sha256(stable_json({d: node_hash(lf.functions[d]) for d in helpers}))[:16]

    own = layers[0].facts if layers else facts
    c.deps, used_consts, used_objs = per_file(own.path)
    own_consts = ctx(own)[1]
    c.constants = {k: own_consts[k]["value"] for k in sorted(used_consts) if "value" in own_consts.get(k, {})}
    # Identity: methods are keyed by the whole class (any change in the class invalidates); a
    # subclass specialisation by every class of its MRO, each with the helpers it uses.
    root = layers[0].cls if layers else fnode
    c.source_hash = node_hash(root)
    c.deps_hash = deps_hash(own, c.deps)
    if receiver is not None:
        for ly in layers[1:]:
            h, uc, _ = per_file(ly.facts.path)
            lc = ctx(ly.facts)[1]
            c.layers.append({"module": ly.module, "file": ly.facts.path, "class": ly.cls.name,
                             "source_hash": node_hash(ly.cls), "deps": h, "deps_hash": deps_hash(ly.facts, h),
                             "constants": {k: lc[k]["value"] for k in sorted(uc) if "value" in lc.get(k, {})}})

    # Other modules whose functions the unit bundles: each binding (alias in the importing module)
    # and each module's helpers and constants are part of the identity, re-checked at install.
    own_files = {os.path.realpath(own.path)} | {os.path.realpath(ly.facts.path) for ly in layers}
    for ch in checkers:
        for d in sorted(ch.deps):
            if d in ch.facts.functions:
                continue
            tf, real, mod = ctx(ch.facts)[3][d]
            b = {"module": modnames.get(os.path.realpath(ch.facts.path)), "file": ch.facts.path, "alias": d,
                 "target_module": mod, "target_file": tf.path, "name": real}
            if b not in c.bindings:
                c.bindings.append(b)
    ext_files = sorted({k[0] for k in seen_f} - own_files)
    for rp in ext_files:
        lf = ctx(module_facts(rp) or own)[0]
        h, uc, _ = per_file(rp)
        lc = ctx(lf)[1]
        c.external.append({"module": modnames.get(rp), "file": lf.path, "deps": h, "deps_hash": deps_hash(lf, h),
                           "constants": {k: lc[k]["value"] for k in sorted(uc) if "value" in lc.get(k, {})}})
    if any(not x["module"] for x in c.external) or any(not b["module"] for b in c.bindings):
        c.reasons.append("cannot name the module of a bundled helper (needed to re-check it at install)")

    # Context shown to the model: per module, its imports, the constants/objects used, helpers,
    # and the class (for a specialisation: each MRO class with the methods the unit resolves to it).
    def module_part(lf: ModuleFacts, mod: str, classes: list) -> str:
        helpers, uc, uo = per_file(lf.path)
        if kind == "function" and os.path.realpath(lf.path) == root_key[0]:
            helpers = [h for h in helpers if h != fnode.name]
        parts = [_imports_source(lf)]
        for n in sorted(uc | uo):
            src = _stmt_source(lf, n)
            if src and len(src) < 4000:
                parts.append(src)
        parts += [ast.get_source_segment(lf.source, lf.functions[d]) or "" for d in helpers]
        parts += classes
        return "\n\n".join(p for p in parts if p)

    ext_parts = []
    for x in c.external:
        lf = ctx(module_facts(x["file"]) or own)[0]
        ext_parts.append(f"# ---- module {x['module']} (helpers used by the unit) ----\n" + module_part(lf, x["module"], []))
    if receiver is None:
        c.context = module_part(facts, row.get("module") or "", [ast.get_source_segment(facts.source, root) or ""])
        if ext_parts:
            c.context = "\n\n".join([f"# ---- module {row.get('module')} ----\n" + c.context] + ext_parts)
    else:
        order = [os.path.realpath(ly.facts.path) for ly in layers]
        chunks = [f"# `{c.qualname}` is `{qual}` inherited by `{layers[0].cls.name}`; `self.<name>` resolves "
                  f"through the MRO {' -> '.join(ly.cls.name for ly in layers)} (classes below are trimmed to "
                  "the members the unit uses)."]
        for rp in dict.fromkeys(order):
            lys = [(i, ly) for i, ly in enumerate(layers) if os.path.realpath(ly.facts.path) == rp]
            classes = [_trimmed_class(ly, {n for n, (li, _) in methods.items() if li == i and n in seen_m})
                       for i, ly in lys]
            lf = lys[0][1].facts
            chunks.append(f"# ---- module {lys[0][1].module} ----\n" + module_part(lf, lys[0][1].module, classes))
        c.context = "\n\n".join(chunks + ext_parts)
    if stored_chunks:
        c.context = "\n\n".join([c.context] + stored_chunks)
    c.eligible = not c.reasons
    estimate(c, s, per_strategy_cost)
    return c


def _trimmed_class(ly: _Layer, keep: set) -> str:
    """A class's header, class-level assignments and the methods in ``keep``."""
    src = ly.facts.source
    bases = [ast.get_source_segment(src, b) or ast.unparse(b) for b in ly.cls.bases]
    bases += [f"{k.arg}={ast.unparse(k.value)}" for k in ly.cls.keywords]
    out = [f"class {ly.cls.name}" + (f"({', '.join(bases)})" if bases else "") + ":"]
    for item in ly.cls.body:
        # __init__ shows the model what the instance attributes hold.
        if isinstance(item, ast.FunctionDef) and (item.name in keep or item.name == "__init__") or \
                isinstance(item, (ast.Assign, ast.AnnAssign)):
            seg = ast.get_source_segment(src, item)
            if seg:
                out.append(" " * item.col_offset + seg)
    if len(out) == 1:
        out.append("    ...  # (no member used by the unit)")
    return "\n".join(out)


def estimate(c: CyCandidate, s: Settings, per_strategy_cost: float) -> None:
    """Rough economics: the unit's inclusive time is native once installed (all callees are bundled
    or are builtins/pure stdlib calls, which stay in C)."""
    # Inclusive time becomes native only when every callee is bundled or stays in C. A callable
    # received or bound as a value is called back into Python: count only the unit's own time.
    calls_back = any(w in ("calls a callable passed or bound as a value", "calls a computed callable")
                     for w in c.warnings)
    removable = c.cumtime if c.eligible and not calls_back else c.tottime
    est_speedup = 8.0 if c.has_loop else 1.5
    overhead = c.ncalls * 0.15e-6
    c.est_saving_per_run = max(0.0, removable * (1 - 1 / est_speedup) - overhead)
    c.est_opt_cost = per_strategy_cost
    if c.est_saving_per_run > 0:
        c.est_break_even_runs = c.est_opt_cost / c.est_saving_per_run
    c.worth_it = (c.eligible and c.est_saving_per_run >= s.min_exclusive_seconds
                  and s.expected_future_runs * c.est_saving_per_run > c.est_opt_cost)


def _subclass_receivers(row: dict, min_share: float = 0.2, limit: int = 3) -> list[str]:
    """Observed receiver classes of a method, other than its defining class, worth a specialisation."""
    st = row.get("self_types") or {}
    q = row.get("qualname") or ""
    if "." not in q or not st:
        return []
    own = f"{_norm_module(row.get('module'))}.{q.split('.')[0]}"
    n = sum(st.values())
    return [t for t, k in sorted(st.items(), key=lambda kv: -kv[1])
            if t != own and k / n >= min_share and t in (row.get("self_mro") or {})][:limit]


def select_units(profile: dict, s: Settings, limit: int = 60, only: list | None = None,
                 per_strategy_cost: float | None = None, provider: str | None = None) -> list[CyCandidate]:
    """Analyse hot functions and methods; mark units subsumed by a selected outer unit. The cost of one
    synthesis is the provider's measured median (the same estimate as the Rust path), 45 s before any."""
    if per_strategy_cost is None:
        from .candidates import strategy_cost
        per_strategy_cost = strategy_cost(provider)
    total = busy_time(profile)
    only = set(only or ())
    out, rows = [], {}
    fglobals: dict = {}
    for row in profile["functions"]:
        for k, v in (row.get("globals") or {}).items():
            fglobals.setdefault(os.path.realpath(row["file"]), {}).setdefault(k, v)
    for i, row in enumerate(profile["functions"]):
        q = row.get("qualname") or row.get("name")
        recv = _subclass_receivers(row)
        wanted = q in only or any(f"{t.rsplit('.', 1)[-1]}.{q.split('.')[-1]}" in only for t in recv)
        if not wanted and (i >= limit or (total and row["cumtime"] / total < s.min_exclusive_share
                                          and row["tottime"] / total < s.min_exclusive_share)):
            continue
        c = analyze_unit(row, s, per_strategy_cost, fglobals)
        rows[c.fid] = row
        out.append(c)
        # A method called on subclasses: one specialised unit per frequent observed subclass. The
        # profiled time is shared among them by receiver count.
        n = sum((row.get("self_types") or {}).values()) or 1
        for t in recv:
            sc = analyze_unit(row, s, per_strategy_cost, fglobals, receiver=t)
            share = row["self_types"][t] / n
            sc.ncalls, sc.tottime, sc.cumtime = int(row["ncalls"] * share), row["tottime"] * share, row["cumtime"] * share
            if sc.eligible:
                estimate(sc, s, per_strategy_cost)
            out.append(sc)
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
