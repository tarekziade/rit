"""Candidate selection: static eligibility analysis, ranking and cost model.

Eligibility is deliberately conservative. A candidate must be a module-level
function written in a restricted, pure subset of Python:

* ints, floats, bools, strings, lists, tuples, dicts; arithmetic/comparisons;
  loops, conditionals, local variables, list/dict comprehensions;
* calls to a whitelist of builtins, ``math`` functions, non-mutating methods,
  and other eligible module-level functions (bundled as dependencies);
* reads of module-level *constants* (immutable values bound exactly once);
* no generators/async, closures, lambdas, try/with, globals/nonlocals, imports,
  reflection, dynamic evaluation, recursion, or mutation of anything that may
  alias an argument.

Static analysis is the first filter only. Purity and aliasing are re-checked
dynamically by the validator (argument mutation and result aliasing), and every
optimisation must still pass differential testing and benchmarking.
"""

from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

from . import rtypes
from .config import Settings, sha256, stable_json

ALLOWED_BUILTINS = {
    "range", "len", "abs", "min", "max", "sum", "int", "float", "str", "bool",
    "enumerate", "zip", "sorted", "reversed", "list", "dict", "tuple", "any", "all",
    "round", "divmod", "pow", "ord", "chr",
}
EXCEPTIONS = {"ValueError", "IndexError", "KeyError", "ZeroDivisionError", "TypeError", "OverflowError"}
PURE_METHODS = {
    "get", "keys", "values", "items", "copy", "index", "count",
    "join", "split", "strip", "lstrip", "rstrip", "lower", "upper", "startswith", "endswith",
    "replace", "find", "rfind", "isdigit", "isalpha", "isalnum", "isspace", "isupper", "islower",
    "zfill", "title", "capitalize", "splitlines", "partition", "rpartition",
}
MUTATING_METHODS = {"append", "extend", "pop", "insert", "remove", "clear", "sort", "reverse", "update", "setdefault"}
MATH_ATTRS = {
    "sqrt", "floor", "ceil", "fabs", "exp", "log", "log2", "log10", "sin", "cos", "tan", "atan", "atan2",
    "hypot", "isqrt", "gcd", "isfinite", "isnan", "isinf", "pi", "e", "inf", "tau", "trunc", "copysign",
}
GENEXP_CONSUMERS = {"sum", "any", "all", "min", "max", "sorted", "list", "tuple", "dict"}
FORBIDDEN_NODES = (
    ast.Yield, ast.YieldFrom, ast.Await, ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef,
    ast.ClassDef, ast.Global, ast.Nonlocal, ast.Try, ast.With, ast.AsyncWith, ast.AsyncFor,
    ast.Import, ast.ImportFrom, ast.Starred, ast.Set, ast.SetComp, ast.NamedExpr, ast.Assert,
    ast.Match, ast.TryStar,
)
# Native entries that block the process (waiting on a child, a lock, a socket, a timer). Their
# self time is idle, not work: counting it would make every unit look cold next to it.
_WAIT_RE = re.compile(r"of 'select\.(e?poll|kqueue|devpoll)' objects|built-in method select\.select|"
                      r"of '_thread\.(lock|RLock)' objects>|method 'acquire' of|built-in method time\.sleep|"
                      r"built-in method posix\.(waitpid|wait|wait3|wait4|waitid)\b|"
                      r"method '(recv|recv_into|accept|control)' of '_socket\.socket' objects|"
                      r"of 'selectors\.|_winapi\.WaitFor")


def is_wait(name: str) -> bool:
    """True for a native profile entry that blocks rather than computes."""
    return bool(_WAIT_RE.search(name))


OTHER_THREAD = ("runs on another thread: cProfile keeps one call stack for all threads, so its self "
                "time mixes in other threads' work")


def busy_time(profile: dict) -> float:
    """Profiled self time minus time spent blocked in native waits: the denominator of the
    hotness threshold. Profiles written before ``wait_tottime`` existed fall back to the native
    entries they kept (the large waits are always among them)."""
    wait = profile.get("wait_tottime")
    if wait is None:
        wait = sum(r["tottime"] for r in profile.get("native_top", []) if is_wait(r["name"]))
    return max(0.0, profile.get("python_tottime", 0) + profile.get("native_tottime", 0) - wait)


# Expressions that are guaranteed to produce a new, unaliased object.
_FRESH_CALLS = {"list", "dict", "sorted", "tuple", "str", "int", "float", "range", "len", "sum", "abs",
                "min", "max", "bool", "round", "ord", "chr", "zip", "enumerate", "reversed", "divmod", "pow"}


# ---------------------------------------------------------------------------
# Module facts
# ---------------------------------------------------------------------------

@dataclass
class ModuleFacts:
    path: str
    source: str
    tree: ast.Module
    functions: dict          # name -> FunctionDef (top level)
    stmt_index: dict         # name -> index of the top-level statement defining it
    assign_counts: dict      # name -> number of top-level bindings
    global_decls: set        # names declared `global` anywhere
    math_aliases: set        # names bound to the math module


@lru_cache(maxsize=64)
def module_facts(path: str) -> ModuleFacts | None:
    try:
        source = Path(path).read_text()
        tree = ast.parse(source, filename=path)
    except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
        return None
    return facts_from_tree(path, source, tree)


def facts_from_tree(path: str, source: str, tree: ast.Module) -> ModuleFacts:
    functions, stmt_index, counts = {}, {}, {}
    math_aliases = set()
    for i, node in enumerate(tree.body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            counts[node.name] = counts.get(node.name, 0) + 1
            stmt_index[node.name] = i
            if isinstance(node, ast.FunctionDef):
                functions[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        counts[n.id] = counts.get(n.id, 0) + (2 if isinstance(node, ast.AugAssign) else 1)
                        stmt_index[n.id] = i
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "math":
                    math_aliases.add(a.asname or "math")
                bound = a.asname or a.name.split(".")[0]
                counts[bound] = counts.get(bound, 0) + 1
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                bound = a.asname or a.name
                counts[bound] = counts.get(bound, 0) + 1
        else:  # loops/ifs/with at top level may bind names too
            for n in ast.walk(node):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    counts[n.id] = counts.get(n.id, 0) + 2
    global_decls = {name for n in ast.walk(tree) if isinstance(n, ast.Global) for name in n.names}
    return ModuleFacts(path, source, tree, functions, stmt_index, counts, global_decls, math_aliases)


def _binop_repeats_container(e: ast.BinOp) -> bool:
    """`[x] * n` where x is itself a container literal/name: elements alias."""
    if not isinstance(e.op, ast.Mult):
        return False
    for side in (e.left, e.right):
        if isinstance(side, ast.List) and any(not isinstance(x, ast.Constant) for x in side.elts):
            return True
    return False


def node_hash(node: ast.AST) -> str:
    """Formatting- and comment-insensitive hash of a definition."""
    return sha256(ast.dump(node, annotate_fields=True, include_attributes=False))


# ---------------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------------

class _Checker:
    def __init__(self, func: ast.FunctionDef, facts: ModuleFacts, consts: dict, immutable_params: set):
        self.f = func
        self.facts = facts
        self.consts = consts
        self.reasons: list[str] = []
        self.deps: set[str] = set()
        self.used_consts: set[str] = set()
        self.uses_math = False
        self.has_loop = False
        a = func.args
        self.params = [x.arg for x in a.posonlyargs + a.args]
        self.immutable_params = immutable_params
        self.locals = self._assigned_names()
        self.fresh = self._fresh_names()
        self.deep_fresh = self._deep_fresh_names()
        self.call_targets = {id(n.func) for n in ast.walk(func) if isinstance(n, ast.Call)}

    def reject(self, why: str, node: ast.AST | None = None):
        where = f" (line {node.lineno})" if node is not None and hasattr(node, "lineno") else ""
        msg = why + where
        if msg not in self.reasons:
            self.reasons.append(msg)

    def _assigned_names(self) -> set:
        out = set()
        for n in ast.walk(self.f):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                out.add(n.id)
        return out

    def _is_fresh_expr(self, e: ast.AST) -> bool:
        if isinstance(e, (ast.Constant, ast.List, ast.Dict, ast.ListComp, ast.DictComp, ast.JoinedStr,
                          ast.Compare, ast.BoolOp, ast.UnaryOp)):
            return True
        if isinstance(e, ast.Tuple):
            return True  # the tuple itself is new; its elements are checked where mutated
        if isinstance(e, ast.BinOp):
            return True  # list + list, str * n, arithmetic: always a new object
        if isinstance(e, ast.IfExp):
            return self._is_fresh_expr(e.body) and self._is_fresh_expr(e.orelse)
        if isinstance(e, ast.Subscript) and isinstance(e.slice, ast.Slice):
            return True  # slicing copies
        if isinstance(e, ast.Call):
            if isinstance(e.func, ast.Name) and e.func.id in _FRESH_CALLS:
                return True
            if isinstance(e.func, ast.Attribute) and e.func.attr in ("copy", "split", "join", "strip", "lower",
                                                                     "upper", "replace", "keys", "values", "items"):
                return True
        return False

    def _fresh_names(self) -> set:
        """Locals whose every binding is a fresh object (safe to mutate)."""
        bindings: dict[str, list] = {}
        skip = getattr(self, "skip", ())  # statements another analysis proved dead
        for n in ast.walk(self.f):
            if id(n) in skip:
                continue
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        bindings.setdefault(t.id, []).append(n.value)
                    elif (isinstance(t, (ast.Tuple, ast.List)) and isinstance(n.value, (ast.Tuple, ast.List))
                          and len(t.elts) == len(n.value.elts)
                          and not any(isinstance(e, ast.Starred) for e in t.elts + n.value.elts)):
                        # ``words, cur = [], []``: element-wise bindings
                        for te, ve in zip(t.elts, n.value.elts):
                            if isinstance(te, ast.Name):
                                bindings.setdefault(te.id, []).append(ve)
                            else:
                                for m in ast.walk(te):
                                    if isinstance(m, ast.Name) and isinstance(m.ctx, ast.Store):
                                        bindings.setdefault(m.id, []).append(None)
                    else:
                        for m in ast.walk(t):
                            if isinstance(m, ast.Name) and isinstance(m.ctx, ast.Store):
                                bindings.setdefault(m.id, []).append(None)
            elif isinstance(n, (ast.AnnAssign,)) and isinstance(n.target, ast.Name) and n.value is not None:
                bindings.setdefault(n.target.id, []).append(n.value)  # ``x: T`` alone binds nothing
            elif isinstance(n, (ast.For, ast.comprehension)):
                for m in ast.walk(n.target):
                    if isinstance(m, ast.Name):
                        bindings.setdefault(m.id, []).append(None)
        fresh = set()
        for name, vals in bindings.items():
            if name in self.params:
                continue
            if all(v is not None and self._is_fresh_expr(v) for v in vals):
                fresh.add(name)
        return fresh

    def _is_deep_fresh_expr(self, e: ast.AST) -> bool:
        """A container whose nested containers are also distinct new objects, e.g.
        ``[[0.0] * w for _ in range(h)]`` (but not ``[[0.0] * w] * h``, whose rows alias)."""
        if isinstance(e, (ast.ListComp, ast.DictComp)):
            elt = e.elt if isinstance(e, ast.ListComp) else e.value
            if isinstance(elt, (ast.Constant, ast.Name, ast.Subscript, ast.Attribute)):
                return isinstance(elt, ast.Constant)
            return self._is_fresh_expr(elt) and not (isinstance(elt, ast.BinOp) and _binop_repeats_container(elt))
        if isinstance(e, ast.List):
            return all(isinstance(x, ast.Constant) or (self._is_fresh_expr(x) and not isinstance(x, ast.Name))
                       for x in e.elts)
        return False

    def _deep_fresh_names(self) -> set:
        out = set()
        for name in self.fresh:
            vals = [n.value for n in ast.walk(self.f) if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
            if vals and all(self._is_deep_fresh_expr(v) for v in vals):
                out.add(name)
        return out

    def _base_name(self, e: ast.AST) -> str | None:
        while isinstance(e, (ast.Subscript, ast.Attribute)):
            e = e.value
        return e.id if isinstance(e, ast.Name) else None

    def _check_mutation_target(self, target: ast.AST, node: ast.AST):
        base = self._base_name(target)
        if base is None:
            self.reject("mutation of a non-name target", node)
        elif base not in self.fresh:
            self.reject(f"mutates '{base}', which may alias an argument or shared object", node)
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Subscript) \
                and base not in self.deep_fresh:
            # x[i][j] = v mutates an element of x, which may alias a nested object
            self.reject(f"mutates a nested element of '{base}' (possible aliasing)", node)

    def run(self) -> None:
        f = self.f
        if f.decorator_list:
            self.reject("decorated function")
        a = f.args
        if a.vararg or a.kwarg or a.kwonlyargs:
            self.reject("uses *args/**kwargs/keyword-only arguments")
        if len(self.params) > 6:
            self.reject("more than 6 parameters")
        if a.defaults and not all(isinstance(d, ast.Constant) for d in a.defaults):
            self.reject("non-constant default arguments")
        genexp_ok = set()
        for node in ast.walk(f):
            if node is f:
                continue
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in GENEXP_CONSUMERS:
                for arg in node.args[:1]:
                    if isinstance(arg, ast.GeneratorExp):
                        genexp_ok.add(id(arg))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join":
                for arg in node.args[:1]:
                    if isinstance(arg, ast.GeneratorExp):
                        genexp_ok.add(id(arg))
        for node in ast.walk(f):
            if node is f:
                continue
            if isinstance(node, (ast.arguments, ast.arg)):
                continue
            if isinstance(node, FORBIDDEN_NODES):
                self.reject(f"unsupported construct: {type(node).__name__}", node)
            elif isinstance(node, ast.GeneratorExp) and id(node) not in genexp_ok:
                self.reject("generator expression outside sum/any/all/min/max/sorted/list/join", node)
            elif isinstance(node, (ast.For, ast.While, ast.ListComp, ast.DictComp, ast.GeneratorExp)):
                self.has_loop = True
                if isinstance(node, (ast.For, ast.While)) and node.orelse:
                    pass  # for/else and while/else are supported Python semantics
            elif isinstance(node, ast.Raise):
                self._check_raise(node)
            elif isinstance(node, ast.Call):
                self._check_call(node)
            elif isinstance(node, ast.Attribute):
                self._check_attribute(node)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                self._check_name(node)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, (ast.Subscript, ast.Attribute)):
                        self._check_mutation_target(t, node)
                    elif isinstance(t, (ast.Tuple, ast.List)):
                        for e in t.elts:
                            if isinstance(e, (ast.Subscript, ast.Attribute)):
                                self._check_mutation_target(e, node)
            elif isinstance(node, ast.AugAssign):
                t = node.target
                if isinstance(t, (ast.Subscript, ast.Attribute)):
                    self._check_mutation_target(t, node)
                elif isinstance(t, ast.Name):
                    # `x += [..]` mutates a list in place; only allowed on fresh names
                    # or parameters observed to be immutable.
                    if t.id not in self.fresh and t.id not in self.immutable_params and \
                            isinstance(node.value, (ast.List, ast.ListComp, ast.Dict, ast.DictComp)):
                        self.reject(f"in-place extension of '{t.id}' (possible aliasing)", node)
                    if t.id in self.params and t.id not in self.immutable_params:
                        self.reject(f"augmented assignment to possibly mutable parameter '{t.id}'", node)
            elif isinstance(node, ast.Delete):
                for t in node.targets:
                    if isinstance(t, ast.Subscript):
                        self._check_mutation_target(t, node)
                    else:
                        self.reject("del of a name", node)
            elif isinstance(node, ast.JoinedStr):
                for v in node.values:
                    if isinstance(v, ast.FormattedValue) and (v.format_spec is not None or v.conversion not in (-1, 115)):
                        self.reject("f-string with format spec or !r/!a conversion", node)

    def _check_raise(self, node: ast.Raise):
        exc = node.exc
        ok = (
            isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id in EXCEPTIONS
            and len(exc.args) <= 1 and not exc.keywords and node.cause is None
        )
        if not ok:
            self.reject("raise of something other than a builtin exception with a message", node)

    def _check_call(self, node: ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name):
            name = fn.id
            if name in self.locals or name in self.params:
                self.reject(f"call of a local value '{name}'", node)
            elif name in self.facts.functions and name not in ALLOWED_BUILTINS:
                if node.keywords:
                    self.reject(f"keyword arguments in call to '{name}'", node)
                self.deps.add(name)
            elif name in EXCEPTIONS:
                pass  # validated by _check_raise
            elif name in ALLOWED_BUILTINS:
                for kw in node.keywords:
                    if kw.arg != "reverse" or name != "sorted":
                        self.reject(f"keyword argument '{kw.arg}' to {name}()", node)
            else:
                self.reject(f"call to unsupported function '{name}'", node)
        elif isinstance(fn, ast.Attribute):
            attr = fn.attr
            if isinstance(fn.value, ast.Name) and fn.value.id in self.facts.math_aliases \
                    and fn.value.id not in self.locals and fn.value.id not in self.params:
                if attr not in MATH_ATTRS:
                    self.reject(f"unsupported math function '{attr}'", node)
                self.uses_math = True
            elif attr in PURE_METHODS:
                if node.keywords:
                    self.reject(f"keyword arguments to .{attr}()", node)
            elif attr in MUTATING_METHODS:
                if attr == "sort" and node.keywords and any(k.arg != "reverse" for k in node.keywords):
                    self.reject(".sort(key=...) is unsupported", node)
                self._check_mutation_target(fn.value, node)
            else:
                self.reject(f"unsupported method '.{attr}()'", node)
        else:
            self.reject("call of a computed callable", node)

    def _check_attribute(self, node: ast.Attribute):
        # Method calls are validated in _check_call; here only allow math constants.
        if id(node) in self.call_targets:  # method calls are checked in _check_call
            return
        if isinstance(node.value, ast.Name) and node.value.id in self.facts.math_aliases and node.attr in MATH_ATTRS:
            self.uses_math = True
            return
        self.reject(f"attribute access '.{node.attr}'", node)

    def _check_name(self, node: ast.Name):
        n = node.id
        if n in self.params or n in self.locals or n in ALLOWED_BUILTINS or n in EXCEPTIONS:
            return
        if n in self.facts.math_aliases:
            return
        if n in self.facts.functions:
            self.deps.add(n)
            return
        c = self.consts.get(n)
        if c is not None and c.get("kind") == "const":
            if self.facts.assign_counts.get(n, 0) != 1 or n in self.facts.global_decls:
                self.reject(f"global '{n}' is not a single-assignment module constant", node)
            else:
                self.used_consts.add(n)
            return
        self.reject(f"reference to unsupported global '{n}'", node)


# ---------------------------------------------------------------------------
# Candidate assembly
# ---------------------------------------------------------------------------

@dataclass
class Candidate:
    fid: str
    file: str
    name: str
    qualname: str
    module: str | None
    line: int
    params: list
    ncalls: int
    tottime: float
    cumtime: float
    eligible: bool = False
    reasons: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    signature: list = field(default_factory=list)
    signatures: list = field(default_factory=list)
    return_type: str | None = None
    deps: list = field(default_factory=list)
    constants: dict = field(default_factory=dict)
    uses_math: bool = False
    has_loop: bool = False
    source: str = ""
    bundle: str = ""
    source_hash: str = ""
    deps_hash: str = ""
    n_samples: int = 0
    # cost model (seconds)
    est_speedup: float = 1.0
    est_saving_per_run: float = 0.0
    est_opt_cost: float = 0.0
    est_break_even_runs: float = float("inf")
    worth_it: bool = False
    projection: dict = field(default_factory=dict)  # synthetic call-site projection (rust_in_time.projections)

    def key_material(self, signature: list | None = None) -> dict:
        return {
            "file": self.file,
            "qualname": self.qualname,
            "source_hash": self.source_hash,
            "deps_hash": self.deps_hash,
            "constants": self.constants,
            "signature": signature if signature is not None else self.signature,
            "return_type": self.return_type,
        }

    def to_json(self) -> dict:
        d = asdict(self)
        if d["est_break_even_runs"] == float("inf"):
            d["est_break_even_runs"] = None
        return d


def _find_def(facts: ModuleFacts, name: str, line: int) -> ast.FunctionDef | None:
    node = facts.functions.get(name)
    if node is None:
        return None
    first = min([node.lineno] + [d.lineno for d in node.decorator_list])
    if line in (node.lineno, first):
        return node
    return None


def analyze_function(row: dict, s: Settings, per_strategy_cost: float | None = None, n_strategies: int = 2) -> Candidate:
    qual = row.get("qualname", row["name"])
    c = Candidate(
        fid=row["id"], file=row["file"], name=row["name"], qualname=qual, module=row.get("module"),
        line=row["line"], params=row.get("argnames", []), ncalls=row["ncalls"],
        tottime=row["tottime"], cumtime=row["cumtime"], n_samples=row.get("n_samples", 0),
    )
    if "qualname" not in row:
        c.reasons.append("no runtime type information recorded")
        return c
    if row.get("other_thread_calls"):
        c.reasons.append(OTHER_THREAD)
        return c
    if "." in qual:
        c.reasons.append("not a module-level function (methods/nested functions unsupported)")
        return c
    if row.get("has_varargs"):
        c.reasons.append("uses *args/**kwargs")
        return c
    facts = module_facts(row["file"])
    if facts is not None and row.get("projection"):
        from .projections import module_with

        src = module_with(facts.source, row["projection"]["source"])
        facts = facts_from_tree(row["file"], src, ast.parse(src))
        c.projection = {k: row["projection"][k] for k in ("of", "index", "callers")}
    if facts is None:
        c.reasons.append("source unavailable")
        return c
    fnode = _find_def(facts, row["name"], row["line"])
    if fnode is None:
        c.reasons.append("definition not found at module level (shadowed or dynamically created)")
        return c
    if facts.assign_counts.get(fnode.name, 0) != 1:
        c.reasons.append("function name is rebound at module level")

    # Signature selection: most frequent fully-supported signature(s).
    sigs = [x for x in row.get("signatures", []) if all(rtypes.is_supported(t) for t in x["sig"])]
    total = sum(x["count"] for x in row.get("signatures", [])) or 1
    if not sigs:
        observed = row.get("signatures", [])
        shown = ", ".join("(" + ", ".join(x["sig"]) + ")" for x in observed[:3]) or "none"
        c.reasons.append(f"no supported argument signature observed (saw {shown})")
    else:
        c.signature = sigs[0]["sig"]
        c.signatures = [x["sig"] for x in sigs if x["count"] / total >= 0.05][:3]
        cover = sum(x["count"] for x in sigs if x["sig"] in c.signatures) / total
        if cover < 0.9:
            c.warnings.append(f"supported signatures cover only {cover:.0%} of observed calls")
    rts = row.get("return_types", {})
    rt = "?"
    for t in rts:
        rt = rtypes.unify(rt, t)
    if rts and rtypes.is_supported(rt, as_return=True):
        c.return_type = rt
    elif rts:
        c.reasons.append(f"unsupported or inconsistent return type ({', '.join(rts)})")
    else:
        c.reasons.append("no return observed")

    consts = row.get("globals", {})
    immutable = {p for i, p in enumerate(c.params) if c.signature and rtypes.is_immutable_type(c.signature[i])}

    # Analyse root + transitive dependencies.
    seen: dict[str, _Checker] = {}
    todo = [fnode.name]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        node = facts.functions[name]
        chk = _Checker(node, facts, consts, immutable if name == fnode.name else set())
        chk.run()
        seen[name] = chk
        for r in chk.reasons:
            c.reasons.append(r if name == fnode.name else f"dependency {name}(): {r}")
        if facts.assign_counts.get(name, 0) != 1:
            c.reasons.append(f"dependency {name}() is rebound at module level")
        todo.extend(chk.deps)
    # Recursion (direct or mutual) is rejected: Rust has no RecursionError and a
    # deep native recursion would abort the process instead of raising.
    graph = {n: ch.deps for n, ch in seen.items()}
    if _has_cycle(graph):
        c.reasons.append("recursive call graph (unsupported: no RecursionError equivalent)")
    c.deps = sorted(n for n in seen if n != fnode.name)
    c.uses_math = any(ch.uses_math for ch in seen.values())
    c.has_loop = any(ch.has_loop for ch in seen.values())
    used_consts = set().union(*(ch.used_consts for ch in seen.values()))
    c.constants = {k: consts[k]["value"] for k in sorted(used_consts)}
    c.source = ast.get_source_segment(facts.source, fnode) or ""
    c.source_hash = node_hash(fnode)
    c.deps_hash = sha256(stable_json({d: node_hash(facts.functions[d]) for d in c.deps}))[:16]
    c.bundle = make_bundle(facts, fnode.name, c.deps, c.constants, c.uses_math)
    c.eligible = not c.reasons
    estimate_economics(c, s, per_strategy_cost, n_strategies)
    return c


def _has_cycle(graph: dict) -> bool:
    WHITE, GREY, BLACK = 0, 1, 2
    color = dict.fromkeys(graph, WHITE)

    def visit(n) -> bool:
        color[n] = GREY
        for m in graph.get(n, ()):
            if color.get(m) == GREY:
                return True
            if color.get(m) == WHITE and visit(m):
                return True
        color[n] = BLACK
        return False

    return any(color[n] == WHITE and visit(n) for n in graph)


def make_bundle(facts: ModuleFacts, root: str, deps: list, constants: dict, uses_math: bool) -> str:
    """A self-contained Python module reproducing the function (reference semantics
    for validation, and the exact source shown to the synthesis backend)."""
    parts = []
    if uses_math:
        for alias in sorted(facts.math_aliases):
            parts.append("import math" if alias == "math" else f"import math as {alias}")
    for k, v in constants.items():
        parts.append(f"{k} = {_py_literal(rtypes.decode(v))}")
    for d in deps:
        parts.append(ast.get_source_segment(facts.source, facts.functions[d]) or "")
    parts.append(ast.get_source_segment(facts.source, facts.functions[root]) or "")
    return "\n\n".join(parts) + "\n"


def _py_literal(v) -> str:
    if isinstance(v, float):
        if v != v:
            return "float('nan')"
        if v in (float("inf"), float("-inf")):
            return f"float('{v}')"
    return repr(v)


# ---------------------------------------------------------------------------
# Economics
# ---------------------------------------------------------------------------

# Calibrated from measurements in benchmarks/ (see RESEARCH.md); deliberately rough.
BOUNDARY_COST_PER_CALL = 0.25e-6      # dispatcher + guard for a few scalar args
CONVERSION_COST_PER_ELEMENT = 15e-9   # strict extraction of one list/dict element
# Default machine-time cost of one strategy (synthesis + build + validation), in
# seconds, before RiT has measured anything. Replaced by the median of measured
# costs from the cache once available (see measured_strategy_cost).
DEFAULT_SYNTH_SECONDS = {"manual": 0.0, "ollama": 120.0}
DEFAULT_SYNTH_SECONDS_REMOTE = 30.0
DEFAULT_BUILD_VALIDATE_SECONDS = 15.0


def strategy_cost(provider: str | None) -> float:
    """Expected machine seconds per synthesis strategy for this provider."""
    from . import cache

    name = (provider or "").split(":")[0]
    measured = []
    for m in cache.all_entries():
        if (m.get("provider") or "").split(":")[0] != name:
            continue
        n = max(1, len(m.get("strategy_results") or {}) or 1)
        c = m.get("costs", {})
        measured.append((c.get("synth_seconds", 0) + c.get("build_seconds", 0) + c.get("validate_seconds", 0)) / n)
    if measured:
        import statistics

        return statistics.median(measured)
    return DEFAULT_SYNTH_SECONDS.get(name, DEFAULT_SYNTH_SECONDS_REMOTE) + DEFAULT_BUILD_VALIDATE_SECONDS


def estimate_economics(c: Candidate, s: Settings, per_strategy_cost: float | None = None, n_strategies: int = 2) -> None:
    # For an eligible candidate every callee is either a builtin or a bundled
    # dependency, so its *inclusive* time is all inside the native region.
    removable = c.cumtime if c.eligible else c.tottime
    c.est_speedup = 15.0 if c.has_loop else 1.5
    per_call_elems = 4.0
    overhead = c.ncalls * (BOUNDARY_COST_PER_CALL + per_call_elems * CONVERSION_COST_PER_ELEMENT)
    c.est_saving_per_run = max(0.0, removable * (1 - 1 / c.est_speedup) - overhead)
    per = per_strategy_cost if per_strategy_cost is not None else DEFAULT_SYNTH_SECONDS_REMOTE + DEFAULT_BUILD_VALIDATE_SECONDS
    c.est_opt_cost = per * n_strategies
    if c.est_saving_per_run > 0:
        c.est_break_even_runs = c.est_opt_cost / c.est_saving_per_run
    c.worth_it = (
        c.eligible
        and c.est_saving_per_run >= s.min_exclusive_seconds
        and s.expected_future_runs * c.est_saving_per_run > c.est_opt_cost
    )


def select_candidates(profile: dict, s: Settings, limit: int = 40, provider: str | None = None,
                      n_strategies: int = 2, only: list | None = None) -> list[Candidate]:
    """`only`: qualnames explicitly requested by the user; they bypass the hotness
    filters (but are still analysed for eligibility)."""
    total = busy_time(profile)
    per = strategy_cost(provider)
    only = set(only or ())
    out = []
    rows = {}
    for i, row in enumerate(profile["functions"]):
        wanted = (row.get("qualname") or row.get("name")) in only
        if not wanted and (i >= limit or (total and row["cumtime"] / total < s.min_exclusive_share
                                          and row["tottime"] / total < s.min_exclusive_share)):
            continue
        c = analyze_function(row, s, per, n_strategies)
        rows[c.fid] = row
        out.append(c)
    out.sort(key=lambda c: (c.worth_it, c.eligible, c.est_saving_per_run, c.tottime), reverse=True)
    # A function whose every caller is an already-selected candidate that bundles
    # it as a dependency is subsumed: optimising it separately saves nothing.
    chosen: list[Candidate] = []
    for c in out:
        if not c.worth_it:
            continue
        callers = rows[c.fid].get("callers", [])
        covering = [x for x in chosen if c.name in x.deps and x.file == c.file]
        if callers and covering and all(any(cl[2] == x.name and cl[0] == x.file for x in covering) for cl in callers):
            c.worth_it = False
            c.warnings.append(f"subsumed: every call comes from {', '.join(x.qualname for x in covering)} "
                              "which bundles it")
            continue
        chosen.append(c)
    return out
