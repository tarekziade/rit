"""Call-site projections: when a caller reads only part of a hot function's result.

``rouge_score`` builds a whole LCS table and its caller reads one cell::

    lcs_table = _lcs_table(target_tokens, prediction_tokens)
    lcs_length = lcs_table[-1][-1]

A native ``_lcs_table`` still has to build and convert the full table. Knowing that only the last
cell is used allows a different algorithm (a bit-parallel LCS computes the length without any
table, RESEARCH §4.17). RiT finds such call sites, adds a synthetic function to the module,

    def _lcs_table__rit_at_m1_m1(ref, can):
        return _lcs_table(ref, can)[-1][-1]

and optimizes it like any other hot function: same eligibility checks, validation against this
Python reference, size tiers. On later runs the import hook adds the synthetic function, installs
its native, and rewrites each matching call site to::

    lcs_length = (_lcs_table__rit_at_m1_m1(target_tokens, prediction_tokens)
                  if _lcs_table is _rit_of__lcs_table__rit_at_m1_m1
                  else _lcs_table(target_tokens, prediction_tokens)[-1][-1])

The identity check keeps the original behaviour if the module's ``_lcs_table`` is rebound later.

A call site qualifies only when the transformation cannot be observed:

- a subscript chain with constant integer indexes applied directly to the call, or
- ``x = f(...)`` immediately followed by ``y = x[i][j]...`` in the same block, where ``x`` appears
  nowhere else in the caller, the caller declares nothing ``global``/``nonlocal`` under that name,
  and reads no ``locals()``/``vars()``/``eval``/``exec``.

Both the callee and the caller must be module-level functions; the call must pass exactly the
callee's positional parameters (no keywords, no unpacking).
"""
from __future__ import annotations

import ast
import copy
from dataclasses import dataclass

from . import rtypes

PREFIX = "_rit_of_"
INTROSPECTION = {"locals", "vars", "eval", "exec", "globals"}


@dataclass(frozen=True)
class Projection:
    of: str              # the callee, a module-level function
    index: tuple         # constant integer indexes, outermost first
    params: tuple        # the callee's parameter names

    @property
    def name(self) -> str:
        return f"{self.of}__rit_at_" + "_".join(f"m{-i}" if i < 0 else str(i) for i in self.index)

    def source(self) -> str:
        args = ", ".join(self.params)
        idx = "".join(f"[{i}]" for i in self.index)
        return f"def {self.name}({args}):\n    return {self.of}({args}){idx}\n"


def _const_index(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant)
            and type(node.operand.value) is int):
        return -node.operand.value
    return None


def _chain(e: ast.AST) -> tuple[ast.AST, tuple] | None:
    """(base, indexes) for ``base[i][j]...`` with constant integer indexes, outermost first."""
    idx = []
    while isinstance(e, ast.Subscript) and isinstance(e.ctx, ast.Load):
        i = _const_index(e.slice)
        if i is None:
            return None
        idx.append(i)
        e = e.value
    if not idx:
        return None
    return e, tuple(reversed(idx))


def _plain_params(fn: ast.FunctionDef) -> tuple | None:
    a = fn.args
    if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or a.defaults or fn.decorator_list:
        return None
    return tuple(p.arg for p in a.args)


def _call_to(e: ast.AST, callee: str, nparams: int) -> bool:
    return (isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == callee
            and len(e.args) == nparams and not e.keywords and not any(isinstance(x, ast.Starred) for x in e.args))


def _name_uses(fn: ast.FunctionDef, name: str) -> int:
    return sum(isinstance(n, ast.Name) and n.id == name for n in ast.walk(fn))


def _introspects(fn: ast.FunctionDef) -> bool:
    return any(isinstance(n, ast.Name) and n.id in INTROSPECTION for n in ast.walk(fn))


def _scoped(fn: ast.FunctionDef, name: str) -> bool:
    return any(isinstance(n, (ast.Global, ast.Nonlocal)) and name in n.names for n in ast.walk(fn))


def _blocks(fn: ast.FunctionDef):
    """Every statement list in ``fn``, nested functions and classes excluded."""
    todo = [fn]
    while todo:
        n = todo.pop()
        for field in ("body", "orelse", "finalbody", "handlers", "cases"):
            v = getattr(n, field, None)
            if isinstance(v, list) and v and isinstance(v[0], ast.stmt):
                yield v
            if isinstance(v, list):
                todo.extend(x for x in v if not isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                                                                 ast.Lambda)))


def _sites(fn: ast.FunctionDef, callee: str, nparams: int):
    """Yield ("expr", subscript_node, call, index) and ("pair", block, i, call, index) sites in fn."""
    if _introspects(fn):
        return
    inner = {id(n.value) for n in ast.walk(fn) if isinstance(n, ast.Subscript)}  # only maximal chains
    for n in ast.walk(fn):
        c = _chain(n) if isinstance(n, ast.Subscript) and id(n) not in inner else None
        if c and _call_to(c[0], callee, nparams):
            yield ("expr", n, c[0], c[1])
    for block in _blocks(fn):
        for i in range(len(block) - 1):
            a, b = block[i], block[i + 1]
            if not (isinstance(a, ast.Assign) and len(a.targets) == 1 and isinstance(a.targets[0], ast.Name)
                    and _call_to(a.value, callee, nparams)):
                continue
            x = a.targets[0].id
            if not (isinstance(b, ast.Assign) and len(b.targets) == 1):
                continue
            c = _chain(b.value)
            if not c or not (isinstance(c[0], ast.Name) and c[0].id == x):
                continue
            if _name_uses(fn, x) != 2 or _scoped(fn, x) or x == callee:
                continue
            yield ("pair", block, i, a.value, c[1])


def find(tree: ast.Module, callee: str) -> dict[Projection, list[str]]:
    """Projections of ``callee`` used by module-level functions of ``tree``, with those callers."""
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    names = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    if callee not in fns or names.count(callee) != 1:
        return {}
    params = _plain_params(fns[callee])
    if params is None:
        return {}
    out: dict[Projection, list[str]] = {}
    for name, fn in fns.items():
        if name == callee:
            continue
        for site in _sites(fn, callee, len(params)):
            p = Projection(callee, site[-1], params)
            if p.name in fns:
                continue
            if name not in out.setdefault(p, []):
                out[p].append(name)
    return out


def module_with(source: str, proj_source: str) -> str:
    """The module source with a synthetic projection function appended (what eligibility and the
    reference bundle see; the line numbers of the original stay unchanged)."""
    return source.rstrip("\n") + "\n\n\n" + proj_source


def extend_profile(prof: dict, samples: dict, only: list | None = None) -> list[str]:
    """Add one synthetic profile row per call-site projection of a profiled module-level
    function, right after the function's own row; returns the names of projections of
    functions listed in ``only`` (they are requested too)."""
    from .candidates import module_facts

    out, wanted = [], []
    for row in prof.get("functions", []):
        out.append(row)
        q = row.get("qualname")
        if not q or "." in q or not row.get("return_types") or not str(row.get("file", "")).endswith(".py"):
            continue
        facts = module_facts(row["file"])
        if facts is None or q not in facts.functions or facts.functions[q].lineno != row.get("line"):
            continue
        for p, callers in find(facts.tree, q).items():
            rts: dict = {}
            for t, n in row["return_types"].items():
                pt = project_type(t, p.index)
                if pt is None:
                    rts = {}
                    break
                rts[pt] = rts.get(pt, 0) + n
            if not rts:
                continue
            calls = sum(cl[3] for cl in row.get("callers", []) if cl[0] == row["file"] and cl[2] in callers)
            share = calls / max(1, row["ncalls"])
            if share == 0:
                continue
            src = module_with(facts.source, p.source())
            line = src.count("\n", 0, src.rindex("def " + p.name)) + 1
            pid = f"{row['id']}@{p.name}"
            out.append({**row, "id": pid, "name": p.name, "qualname": p.name, "line": line,
                        "ncalls": calls, "tottime": row["cumtime"] * share, "cumtime": row["cumtime"] * share,
                        "return_types": rts, "callers": [],
                        "projection": {"of": q, "index": list(p.index), "source": p.source(), "callers": callers}})
            if row["id"] in samples:
                samples[pid] = samples[row["id"]]
            if only and q in only:
                wanted.append(p.name)
    prof["functions"] = out
    return wanted


def project_type(t: str, index: tuple) -> str | None:
    """The type of ``value[i][j]...`` for a value of RiT type ``t``, or None if unknown."""
    try:
        node = rtypes.parse(t)
    except (AssertionError, ValueError):
        return None
    for i in index:
        if node[0] == "list" and len(node) == 2:
            node = node[1]
        elif node[0] == "tuple" and -len(node[1]) <= i < len(node[1]):
            node = node[1][i]
        else:
            return None
    return rtypes.render(node)


def rewrite_callers(tree: ast.Module, proj: Projection) -> int:
    """Rewrite every qualifying call site of ``proj`` in ``tree``; returns how many."""
    guard = PREFIX + proj.name
    n = 0
    for fn in [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name not in (proj.of, proj.name)]:
        sites = [s for s in _sites(fn, proj.of, len(proj.params)) if s[-1] == proj.index]
        for s in sites:  # expression sites first: replacing them leaves every block intact
            if s[0] == "expr":
                _replace(fn, s[1], _guarded(s[2], proj, guard))
                n += 1
        # Then pairs, from the end of each block, so earlier positions stay valid.
        for s in sorted((s for s in sites if s[0] == "pair"), key=lambda s: -s[2]):
            _, block, i, call, _ = s
            block[i + 1].value = _guarded(call, proj, guard)
            del block[i]
            n += 1
    if n:
        ast.fix_missing_locations(tree)
    return n


def _guarded(call: ast.Call, proj: Projection, guard: str) -> ast.expr:
    fast = ast.Call(func=ast.Name(proj.name, ast.Load()), args=[copy.deepcopy(a) for a in call.args], keywords=[])
    slow: ast.expr = copy.deepcopy(call)
    for i in proj.index:
        slow = ast.Subscript(value=slow, slice=ast.Constant(i), ctx=ast.Load())
    test = ast.Compare(left=ast.Name(proj.of, ast.Load()), ops=[ast.Is()], comparators=[ast.Name(guard, ast.Load())])
    e = ast.IfExp(test=test, body=fast, orelse=slow)
    for x in ast.walk(e):
        ast.copy_location(x, call)
    # The fast branch is evaluated instead of the slow one, never both: the arguments run once.
    return e


def _replace(root: ast.AST, old: ast.AST, new: ast.AST) -> None:
    for parent in ast.walk(root):
        for field, v in ast.iter_fields(parent):
            if v is old:
                setattr(parent, field, new)
                return
            if isinstance(v, list):
                for k, x in enumerate(v):
                    if x is old:
                        v[k] = new
                        return
