"""What-if analysis: which hot *methods* would be eligible under "tier-1" support.

Tier 1 = methods that only *read* plain-data state from ``self``. Such a method is
equivalent to a pure function of ``(self.a, self.b, ..., args)``, so it could keep
RiT's model unchanged: per-call guards (exact ``type(self)`` plus the usual type
checks on the lifted attributes), fallback, shadow execution. The runtime does not
implement this; this module only measures how much hot code it would unlock.

A method qualifies when:

* it is defined directly in a module-level class (``Class.method``), undecorated
  or ``@staticmethod``;
* every use of ``self`` is ``self.attr`` where, as recorded at runtime, ``attr``
  is instance data of a supported type, or a plain value found on the class
  (treated as a constant), or ``self.m(...)`` calling another method of the same
  class that qualifies too (bundled as a dependency);
* the rewritten function passes the regular eligibility checker (purity,
  aliasing, supported constructs and calls), with observed argument and return
  types supported.

Rejections are classified so the report can say *why* hot methods stay out
(``self`` escapes, ``self`` mutated, foreign-object state, unsupported body...).
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field

from . import rtypes
from .candidates import Candidate, _Checker, _has_cycle, estimate_economics, facts_from_tree, module_facts
from .config import Settings

# Categories, in the order the report lists them.
CATEGORIES = {
    "eligible": "tier-1 eligible",
    "nested": "nested class / closure / not found",
    "decorated": "classmethod / property / other decorator",
    "self_escapes": "self used as a value (passed, returned, iterated)",
    "self_mutated": "writes or mutates self state (tier 2)",
    "foreign_state": "reads non-plain state from self (objects, tensors, ...)",
    "self_call": "calls a method that does not qualify",
    "dynamic": "dynamic attribute lookup / descriptors",
    "args": "arguments or return value not plain data",
    "body": "body uses unsupported constructs or calls",
    "no_types": "no runtime information",  # last: a real blocker elsewhere is more informative
}


@dataclass
class MethodVerdict:
    fid: str
    qualname: str
    file: str
    line: int
    tottime: float
    cumtime: float
    ncalls: int
    category: str
    reasons: list = field(default_factory=list)
    lifted: dict = field(default_factory=dict)   # attr -> type
    deps: list = field(default_factory=list)
    candidate: Candidate | None = None


def _class_and_method(facts, qual: str, line: int):
    parts = qual.split(".")
    if len(parts) != 2 or "<locals>" in qual:
        return None, None
    cls_name, meth = parts
    for node in facts.tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == meth:
                    first = min([item.lineno] + [d.lineno for d in item.decorator_list])
                    if line in (item.lineno, first):
                        return node, item
    return None, None


def _methods_of(cls: ast.ClassDef) -> dict:
    return {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}


def _decorator_kind(fn: ast.FunctionDef) -> str | None:
    if not fn.decorator_list:
        return None
    if len(fn.decorator_list) == 1 and isinstance(fn.decorator_list[0], ast.Name) \
            and fn.decorator_list[0].id == "staticmethod":
        return "static"
    return "other"


def _attr_type(kinds: dict) -> str:
    """Unify the recorded kinds of one attribute into a single type or marker."""
    t = "?"
    for k in kinds:
        if k in ("method", "descriptor", "dynamic") or k.startswith("class:"):
            return k if len(kinds) == 1 else "mixed"
        t = rtypes.unify(t, k)
    return t


class _Lifter(ast.NodeTransformer):
    """Rewrite one method body into a plain function. Collects problems instead of
    raising, so the report can classify them."""

    def __init__(self, cls_name: str, self_name: str, attrs: dict, methods: dict):
        self.cls = cls_name
        self.self_name = self_name
        self.attrs = attrs          # attr -> unified recorded kind
        self.methods = methods      # method name -> FunctionDef in the same class
        self.lifted: dict[str, str] = {}
        self.consts: dict[str, str] = {}
        self.deps: set[str] = set()
        self.problems: list[tuple[str, str]] = []  # (category, message)

    def _is_self(self, n) -> bool:
        return isinstance(n, ast.Name) and n.id == self.self_name

    def problem(self, cat: str, msg: str, node: ast.AST):
        self.problems.append((cat, f"{msg} (line {getattr(node, 'lineno', '?')})"))

    def visit_Call(self, node: ast.Call):
        f = node.func
        if isinstance(f, ast.Attribute) and self._is_self(f.value):
            name = f.attr
            if name in self.methods:
                self.deps.add(name)
                node.args = [self.visit(a) for a in node.args]
                node.keywords = [self.visit(k) for k in node.keywords]
                node.func = ast.copy_location(ast.Name(id=f"{self.cls}__{name}", ctx=ast.Load()), f)
                node.args = [ast.Name(id=self.self_name, ctx=ast.Load())] + node.args  # resolved later
                return node
            kind = self.attrs.get(name)
            if kind in ("method", None):
                self.problem("self_call", f"calls self.{name}(), not a method of this class", node)
            elif kind in ("descriptor", "dynamic", "mixed") or kind.startswith("class:"):
                self.problem("dynamic", f"calls self.{name}() which resolves to a {kind}", node)
            else:  # an instance attribute holding a callable object
                self.problem("foreign_state", f"calls self.{name}(), an object stored on self ({kind})", node)
            return node
        return self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute):
        if not self._is_self(node.value):
            return self.generic_visit(node)
        name = node.attr
        if not isinstance(node.ctx, ast.Load):
            self.problem("self_mutated", f"assigns self.{name}", node)
            return node
        kind = self.attrs.get(name)
        if kind is None:
            self.problem("no_types", f"self.{name} was never observed", node)
            return node
        if kind in ("descriptor", "dynamic", "mixed", "method"):
            self.problem("dynamic", f"self.{name} resolves to a {kind}", node)
            return node
        if kind.startswith("class:"):
            t = kind.removeprefix("class:")
            if not rtypes.is_supported(t):
                self.problem("foreign_state", f"self.{name} is class-level {t}", node)
            self.consts[name] = t
            return ast.copy_location(ast.Name(id=f"{self.cls}_{name}", ctx=ast.Load()), node)
        if not rtypes.is_supported(kind):
            self.problem("foreign_state", f"self.{name} is {kind}", node)
            return node
        self.lifted[name] = kind
        return ast.copy_location(ast.Name(id=f"self_{name}", ctx=ast.Load()), node)

    def visit_Name(self, node: ast.Name):
        if node.id == self.self_name:
            self.problem("self_escapes", "self used as a value", node)
        return node


def _mutated_lifted(fn: ast.FunctionDef, lifted: set) -> list[str]:
    """In-place mutation of lifted state (``self.x.append``, ``self.x[i] = v``)."""
    out = []
    for n in ast.walk(fn):
        tgt = None
        if isinstance(n, (ast.Assign, ast.AugAssign, ast.Delete)):
            for t in (n.targets if isinstance(n, (ast.Assign, ast.Delete)) else [n.target]):
                while isinstance(t, (ast.Subscript, ast.Attribute)):
                    t = t.value
                    tgt = t
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in (
                "append", "extend", "pop", "insert", "remove", "clear", "sort", "reverse", "update", "setdefault"):
            tgt = n.func.value
        if isinstance(tgt, ast.Name) and tgt.id.startswith("self_") and tgt.id[5:] in lifted:
            out.append(f"mutates self.{tgt.id[5:]} in place (line {n.lineno})")
    return out


def analyze_method(row: dict, s: Settings, class_attrs: dict | None = None) -> MethodVerdict:
    """``class_attrs``: recorded attribute kinds merged over every profiled method of
    the same class (a helper's attributes are recorded on the helper's own row)."""
    qual = row.get("qualname", row["name"])
    v = MethodVerdict(row["id"], qual, row["file"], row["line"], row["tottime"], row["cumtime"],
                      row["ncalls"], "eligible")

    warns: list[str] = []

    def done(cat: str, *reasons: str) -> MethodVerdict:
        v.category = cat
        v.reasons.extend(reasons)
        v.reasons.extend(warns)
        return v

    if "qualname" not in row:
        return done("no_types", "no runtime type information recorded")
    facts = module_facts(row["file"])
    if facts is None:
        return done("nested", "source unavailable")
    cls, fn = _class_and_method(facts, qual, row["line"])
    if fn is None:
        return done("nested", "not a method of a module-level class")
    deco = _decorator_kind(fn)
    if deco == "other":
        return done("decorated", "decorated method")
    params = [a.arg for a in fn.args.posonlyargs + fn.args.args]
    if fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs:
        return done("args", "uses *args/**kwargs/keyword-only arguments")
    sigs = row.get("signatures", [])
    is_method = deco is None
    if is_method and not params:
        return done("args", "no self parameter")
    merged = dict(class_attrs or {})
    for k, kinds in (row.get("self_attrs") or {}).items():
        merged[k] = {**merged.get(k, {}), **kinds}
    attrs = {k: _attr_type(kinds) for k, kinds in merged.items()}
    if is_method and len(row.get("self_types") or {}) > 1:
        warns.append("warning: several receiver types observed (subclasses share this method)")

    # Arguments other than self must be plain data.
    arg_sigs = [x["sig"][1:] if is_method else x["sig"] for x in sigs]
    supported = [sg for sg in arg_sigs if all(rtypes.is_supported(t) for t in sg)]
    rts = row.get("return_types", {})
    rt = "?"
    for t in rts:
        rt = rtypes.unify(rt, t)
    arg_problem = None
    if not supported:
        arg_problem = f"argument types not plain data (saw {arg_sigs[0] if arg_sigs else 'none'})"
    elif not rts or not rtypes.is_supported(rt, as_return=True):
        arg_problem = f"return type not plain data ({', '.join(rts) or 'none'})"

    # Lift root + same-class method dependencies.
    methods = _methods_of(cls)
    lifted_fns: dict[str, ast.FunctionDef] = {}
    problems: list[tuple[str, str]] = []
    all_lifted: dict[str, str] = {}
    all_consts: dict[str, str] = {}
    todo = [fn.name]
    while todo:
        name = todo.pop()
        if name in lifted_fns:
            continue
        m = methods[name]
        if name != fn.name and _decorator_kind(m) == "other":
            problems.append(("self_call", f"calls decorated method self.{name}()"))
            continue
        sp = [a.arg for a in m.args.posonlyargs + m.args.args]
        mm = copy.deepcopy(m)
        mm.decorator_list = []
        self_name = sp[0] if (_decorator_kind(m) is None and sp) else None
        if self_name is None:
            lifter = _Lifter(cls.name, "\0", attrs, methods)
        else:
            lifter = _Lifter(cls.name, self_name, attrs, methods)
            mm.args.args = mm.args.args[1:] if mm.args.args else mm.args.args
        mm.body = [lifter.visit(st) for st in mm.body]
        problems += [(c, (m_ if name == fn.name else f"in {name}(): {m_}")) for c, m_ in lifter.problems]
        all_lifted.update(lifter.lifted)
        all_consts.update(lifter.consts)
        mm.name = fn.name if name == fn.name else f"{cls.name}__{name}"
        lifted_fns[name] = mm
        todo.extend(lifter.deps)

    if problems:
        order = list(CATEGORIES)
        cat = min((c for c, _ in problems), key=order.index)
        first = [m for c, m in problems if c == cat]
        return done(cat, *dict.fromkeys(first + [m for c, m in problems if c != cat]))
    if arg_problem:
        return done("args", arg_problem)

    # Every function takes the full lifted state first (simple and conservative),
    # then its own arguments; self.m(...) calls pass the state through.
    state = sorted(all_lifted)
    for mm in lifted_fns.values():
        mm.args.args = [ast.arg(arg=f"self_{a}") for a in state] + mm.args.args
        for n in ast.walk(mm):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id.startswith(f"{cls.name}__") \
                    and n.args and isinstance(n.args[0], ast.Name) and not n.args[0].id.startswith("self_"):
                n.args = [ast.Name(id=f"self_{a}", ctx=ast.Load()) for a in state] + n.args[1:]
    mutations = [msg for mm in lifted_fns.values() for msg in _mutated_lifted(mm, set(all_lifted))]
    if mutations:
        return done("self_mutated", *mutations)

    # Synthetic module: class constants as single assignments, then the functions.
    body: list[ast.stmt] = []
    consts = dict(row.get("globals", {}))
    for name in sorted(all_consts):
        cname = f"{cls.name}_{name}"
        body.append(ast.Assign(targets=[ast.Name(id=cname, ctx=ast.Store())], value=ast.Constant(None), lineno=1))
        consts[cname] = {"kind": "const", "value": None}
    body += list(lifted_fns.values())
    mod = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    for imp in facts.tree.body:  # keep math aliases resolvable
        if isinstance(imp, ast.Import) and any(a.name == "math" for a in imp.names):
            mod.body.insert(0, imp)
    src = ast.unparse(mod)
    sfacts = facts_from_tree(row["file"], src, ast.parse(src))

    sig = list(supported[0])
    state_types = [all_lifted[a] for a in state]
    immutable = {p for p, t in zip([f"self_{a}" for a in state] + params[1 if is_method else 0:], state_types + sig)
                 if rtypes.is_immutable_type(t)}
    reasons, seen = [], {}
    todo = [fn.name]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        node = sfacts.functions[name]
        chk = _Checker(node, sfacts, consts, immutable if name == fn.name else set())
        chk.run()
        seen[name] = chk
        for r in chk.reasons:
            if r.startswith("more than 6 parameters"):
                continue  # the lifted state adds parameters; a tier-1 runtime would pass it as one struct
            reasons.append(r if name == fn.name else f"dependency {name}(): {r}")
        todo.extend(chk.deps)
    if _has_cycle({n: ch.deps for n, ch in seen.items()}):
        reasons.append("recursive call graph")
    v.lifted = {a: all_lifted[a] for a in state}
    v.deps = sorted(n for n in lifted_fns if n != fn.name)
    if reasons:
        return done("body", *reasons)
    v.reasons.extend(warns)

    c = Candidate(fid=row["id"], file=row["file"], name=fn.name, qualname=qual, module=row.get("module"),
                  line=row["line"], params=params, ncalls=row["ncalls"], tottime=row["tottime"],
                  cumtime=row["cumtime"])
    c.eligible = True
    c.has_loop = any(ch.has_loop for ch in seen.values())
    c.signature = state_types + sig
    c.return_type = rt
    estimate_economics(c, s)
    v.candidate = c
    return v


def is_method_row(row: dict) -> bool:
    q = row.get("qualname")
    return bool(q) and "." in q and "<locals>" not in q


def method_whatif(profile: dict, s: Settings) -> list[MethodVerdict]:
    """Analyse every recorded method among the profile's hot functions."""
    rows = [r for r in profile["functions"] if is_method_row(r)]
    by_class: dict[tuple, dict] = {}
    for r in rows:
        acc = by_class.setdefault((r["file"], r["qualname"].split(".")[0]), {})
        for k, kinds in (r.get("self_attrs") or {}).items():
            acc.setdefault(k, {}).update(kinds)
    return [analyze_method(r, s, by_class.get((r["file"], r["qualname"].split(".")[0]))) for r in rows]


def summarize(verdicts: list[MethodVerdict], profile: dict) -> list[str]:
    out = []
    py = profile.get("python_tottime", 0.0) or 1e-9
    total_self = sum(v.tottime for v in verdicts)
    out.append(f"Method what-if (tier 1: methods that only read plain-data state from self; not implemented):")
    out.append(f"  {len(verdicts)} hot methods, {total_self:.3f}s self time "
               f"({total_self / py:.0%} of profiled Python self time)")
    by_cat: dict[str, list[MethodVerdict]] = {}
    for v in verdicts:
        by_cat.setdefault(v.category, []).append(v)
    out.append(f"  {'category':52s} {'methods':>7} {'self s':>8} {'share':>6}")
    for cat, label in CATEGORIES.items():
        vs = by_cat.get(cat, [])
        if not vs:
            continue
        t = sum(v.tottime for v in vs)
        out.append(f"  {label:52s} {len(vs):>7} {t:8.3f} {t / py:6.1%}")
    elig = sorted(by_cat.get("eligible", []), key=lambda v: v.cumtime, reverse=True)
    if elig:
        out.append("  eligible methods (by inclusive time):")
        for v in elig[:10]:
            c = v.candidate
            econ = (f"est. save {c.est_saving_per_run:.3f}s/run" + (", worth it" if c.worth_it else ", not worth it")) \
                if c else ""
            state = ", ".join(f"{k}: {t}" for k, t in v.lifted.items()) or "-"
            out.append(f"    {v.tottime:7.3f} {v.cumtime:7.3f} {v.ncalls:>8}  {v.qualname[:40]:40s} {econ}")
            out.append(f"{'':38s}state: {state[:100]}")
    near = sorted((v for v in verdicts if v.category != "eligible"), key=lambda v: v.tottime, reverse=True)
    if near:
        out.append("  top rejected methods:")
        for v in near[:8]:
            out.append(f"    {v.tottime:7.3f} {v.qualname[:40]:40s} {CATEGORIES[v.category]}: "
                       f"{(v.reasons[0] if v.reasons else '')[:80]}")
    return out
