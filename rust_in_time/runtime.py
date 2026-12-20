"""Transparent substitution of optimised functions.

Interception mechanism (see RESEARCH.md for the comparison with alternatives):
at *load time* of a module that has active cache entries — the ``__main__``
script (run by RiT itself) or an imported module (via a ``sys.meta_path``
finder that only activates for module names present in the index) — the
module's AST is compiled with one extra statement inserted after each
optimised ``def`` (or after the last module constant it reads)::

    f = __import__("rust_in_time.runtime", fromlist=["install"]).install(f, (keys...))

Because the binding is replaced before any other code of the module can
capture a reference, every later reference (``from m import f``, callbacks,
recursion through the global name) sees the native dispatcher. Source files
are never modified. Functions defined in modules imported *before* RiT starts
(e.g. stdlib modules imported by ``site``) are not intercepted.

``install`` never raises: any problem (changed constants, missing/tampered
artifact, load failure) leaves the original Python function in place.
"""

from __future__ import annotations

import ast
import atexit
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import sys
import time
import types
from functools import partial
from pathlib import Path

from . import cache
from .config import env_flag, log, rit_home, settings
from .rtypes import decode, strict_equal

_INDEX: dict | None = None
ACTIVE: list = []  # (key, qualname, module object) of installed natives
ORIGINALS: dict = {}  # installed dispatcher -> the Python function it replaces
EVENTS: list = []


def index() -> dict:
    global _INDEX
    if _INDEX is None:
        _INDEX = {"files": {}, "modules": {}} if env_flag("RIT_DISABLE") else cache.load_index()
    return _INDEX


def entries_for_file(path: str) -> list:
    return index()["files"].get(os.path.realpath(path), [])


# ---------------------------------------------------------------------------
# AST rewriting
# ---------------------------------------------------------------------------

def rewrite(tree: ast.Module, path: str, entries: list) -> list[str]:
    """Insert install statements; returns the keys that were wired in."""
    from .candidates import facts_from_tree, node_hash, stable_json, sha256

    if not entries:
        return []
    facts = facts_from_tree(path, "", tree)
    by_name: dict[str, list] = {}
    for e in entries:
        by_name.setdefault(e["qualname"], []).append(e)
    inserts: dict[int, list] = {}
    placed: dict[str, int] = {}
    wired = []
    for name, es in by_name.items():
        if es[0].get("projection"):
            continue  # below, once the function it projects is placed
        if "." in name:  # method of a module-level class (Cython backend)
            stmt = _rewrite_method(tree, facts, name, es)
            if stmt is not None:
                pos, st, ok = stmt
                inserts.setdefault(pos, []).append(st)
                wired.extend(ok)
            continue
        node = facts.functions.get(name)
        if node is None:
            continue
        h = node_hash(node)
        ok = []
        for e in es:
            if e["source_hash"] != h:
                continue  # source changed since optimisation: stale entry, keep Python
            deps = e.get("deps", [])
            if any(d not in facts.functions for d in deps):
                continue
            dh = sha256(stable_json({d: node_hash(facts.functions[d]) for d in deps}))[:16]
            if dh != e.get("deps_hash"):
                continue
            ok.append(e["key"])
        if not ok:
            continue
        # After the def, its dependencies and every constant it reads are bound.
        after = [facts.stmt_index[name]] + [facts.stmt_index[d] for d in es[0].get("deps", []) if d in facts.stmt_index]
        after += [facts.stmt_index[c] for c in es[0].get("constants", {}) if c in facts.stmt_index]
        pos = max(after)
        inserts.setdefault(pos, []).append(_install_stmt(name, ok, tree.body[facts.stmt_index[name]]))
        placed[name] = pos
        wired.extend(ok)
    for name, es in by_name.items():
        if es[0].get("projection"):
            got = _rewrite_projection(tree, facts, name, es, placed)
            if got:
                pos, stmts, ok = got
                inserts.setdefault(pos, []).extend(stmts)
                wired.extend(ok)
    for pos in sorted(inserts, reverse=True):
        tree.body[pos + 1:pos + 1] = inserts[pos]
    ast.fix_missing_locations(tree)
    return wired


def _rewrite_projection(tree: ast.Module, facts, name: str, es: list, placed: dict):
    """Add the synthetic projection function after the function it projects (and after that
    function's own install, if any), install its native, and rewrite the call sites that use it
    (``rust_in_time.projections``). Nothing is added when no call site matches any more."""
    from .candidates import node_hash, sha256, stable_json
    from .projections import PREFIX, Projection, _plain_params, rewrite_callers

    pj = es[0]["projection"]
    of = pj["of"]
    fn = facts.functions.get(of)
    if fn is None or facts.assign_counts.get(of, 0) != 1:
        return None
    params = _plain_params(fn)
    if params is None:
        return None
    proj = Projection(of, tuple(pj["index"]), params)
    if proj.name != name or name in facts.assign_counts:
        return None
    node = ast.parse(proj.source()).body[0]
    h = node_hash(node)
    ok = []
    for e in es:
        deps = e.get("deps", [])
        if e["source_hash"] != h or any(d not in facts.functions for d in deps):
            continue
        if sha256(stable_json({d: node_hash(facts.functions[d]) for d in deps}))[:16] != e.get("deps_hash"):
            continue
        ok.append(e["key"])
    if not ok or not rewrite_callers(tree, proj):
        return None
    after = [placed.get(of, facts.stmt_index[of])] + [facts.stmt_index[d] for d in es[0].get("deps", [])
                                                       if d in facts.stmt_index]
    after += [facts.stmt_index[c] for c in es[0].get("constants", {}) if c in facts.stmt_index]
    anchor = tree.body[facts.stmt_index[of]]
    guard = ast.parse(f"{PREFIX}{name} = {of}").body[0]
    for st in (node, guard):
        for n in ast.walk(st):
            n.lineno = n.end_lineno = getattr(anchor, "end_lineno", anchor.lineno)
            n.col_offset = n.end_col_offset = 0
    return max(after), [node, guard, _install_stmt(name, ok, anchor)], ok


def _rewrite_method(tree: ast.Module, facts, qual: str, es: list):
    from .candidates import node_hash, stable_json, sha256

    cls_name, meth = qual.split(".", 1)
    idx = next((i for i, n in enumerate(tree.body) if isinstance(n, ast.ClassDef) and n.name == cls_name), None)
    if idx is None or sum(isinstance(n, ast.ClassDef) and n.name == cls_name for n in tree.body) != 1:
        return None
    h = node_hash(tree.body[idx])
    ok = []
    for e in es:
        deps = e.get("deps", [])
        if e["source_hash"] != h or any(d not in facts.functions for d in deps):
            continue
        if sha256(stable_json({d: node_hash(facts.functions[d]) for d in deps}))[:16] != e.get("deps_hash"):
            continue
        ok.append(e["key"])
    if not ok:
        return None
    after = [idx] + [facts.stmt_index[d] for d in es[0].get("deps", []) if d in facts.stmt_index]
    after += [facts.stmt_index[c] for c in es[0].get("constants", {}) if c in facts.stmt_index]
    src = (f"__import__('rust_in_time.runtime', fromlist=['install_method']).install_method("
           f"{cls_name}, {meth!r}, {tuple(ok)!r})")
    stmt = ast.parse(src).body[0]
    anchor = tree.body[idx]
    for n in ast.walk(stmt):
        n.lineno = n.end_lineno = getattr(anchor, "end_lineno", anchor.lineno)
        n.col_offset = n.end_col_offset = 0
    return max(after), stmt, ok


def _install_stmt(name: str, keys: list, anchor: ast.AST) -> ast.stmt:
    src = f"{name} = __import__('rust_in_time.runtime', fromlist=['install']).install({name}, {tuple(keys)!r})"
    stmt = ast.parse(src).body[0]
    for n in ast.walk(stmt):
        n.lineno = getattr(anchor, "end_lineno", anchor.lineno)  # type: ignore[attr-defined]
        n.end_lineno = n.lineno
        n.col_offset = 0
        n.end_col_offset = 0
    return stmt


def installable(path: str, entries: list | None = None) -> dict[str, list]:
    """qualname -> keys of the entries the import hook would wire into ``path`` as it is now."""
    es = entries_for_file(path) if entries is None else entries
    if not es:
        return {}
    try:
        tree = ast.parse(Path(path).read_bytes())
    except (OSError, SyntaxError, ValueError):
        return {}
    wired = set(rewrite(tree, path, es))
    out: dict[str, list] = {}
    for e in es:
        if e["key"] in wired:
            out.setdefault(e["qualname"], []).append(e["key"])
    return out


def install_loaded(exclude: tuple[str, str] | None = None):
    """Install the active entries into modules that are already imported, as the import hook
    would have done at import time, including ``from m import f`` bindings elsewhere. Used by the
    validators to time the *installed* state a new unit competes with. ``exclude`` is a
    (realpath, qualname) never installed (the unit being validated). Returns (undo, qualnames)."""
    patched: list = []  # (owner, attribute, existed before, previous value)
    swap: dict = {}
    done: list = []
    first = len(ACTIVE)
    mods = list({id(m): m for m in list(sys.modules.values()) if isinstance(m, types.ModuleType)}.values())
    for mod in mods:
        f = getattr(mod, "__file__", None)
        if not f or not f.endswith(".py"):
            continue
        es = [e for e in entries_for_file(f) if (os.path.realpath(f), e["qualname"]) != exclude]
        for q, keys in installable(f, es).items():
            if "." in q:
                cname, meth = q.split(".", 1)
                cls = mod.__dict__.get(cname)
                if not isinstance(cls, type):
                    continue
                had, old = meth in cls.__dict__, cls.__dict__.get(meth)
                install_method(cls, meth, keys)
                if cls.__dict__.get(meth) is not old:
                    patched.append((cls, meth, had, old))
                    done.append(q)
            else:
                fn = mod.__dict__.get(q)
                if not isinstance(fn, types.FunctionType):
                    continue
                new = install(fn, keys)
                if new is not fn:
                    setattr(mod, q, new)
                    patched.append((mod, q, True, fn))
                    swap[fn] = new
                    done.append(q)
    if swap:
        for mod in mods:
            for k, v in list(mod.__dict__.items()):
                if isinstance(v, types.FunctionType) and v in swap and mod.__dict__[k] is v:
                    setattr(mod, k, swap[v])
                    patched.append((mod, k, True, v))
    for _key, _q, m in ACTIVE[first:]:
        m.set_shadow(0, 0)

    def undo() -> None:
        for owner, attr, had, old in reversed(patched):
            if had:
                setattr(owner, attr, old)
            else:
                delattr(owner, attr)
        del ACTIVE[first:]

    return undo, done


# ---------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------

def _entry(key: str) -> dict | None:
    for lst in index()["files"].values():
        for e in lst:
            if e["key"] == key:
                return e
    return None


def _on_event(key: str, qualname: str, event: str, detail: str) -> None:
    EVENTS.append({"t": time.time(), "key": key, "event": event, "detail": detail})
    log(f"{event}: {qualname} ({detail}); falling back to Python permanently")
    if event == "deopt":
        try:
            cache.set_status(key, "deopt", detail)
        except Exception:  # noqa: BLE001
            pass


def _load_ext(e: dict):
    so = Path(e["so"])
    if not so.exists():
        raise FileNotFoundError(so)
    import hashlib

    if hashlib.sha256(so.read_bytes()).hexdigest() != e["so_sha256"]:
        raise RuntimeError("artifact hash mismatch (tampered or corrupted cache)")
    loader = importlib.machinery.ExtensionFileLoader(e["modname"], str(so))
    spec = importlib.util.spec_from_file_location(e["modname"], str(so), loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def _tiers(e: dict) -> list[dict]:
    """Entries to load for ``e``, innermost first. A size-tiered entry gives one per tier: the last
    tier (no size limit) is innermost, and each outer tier declines inputs above its ``max_size``
    to the one inside it. Tiers need ``set_max_size`` in every module; otherwise ``e`` alone."""
    tiers = e.get("tiers")
    if not tiers:
        return [e]
    out = [{**e, "so": t["so"], "modname": t["modname"], "so_sha256": t["so_sha256"],
            "speedup": t.get("speedup", e.get("speedup")), "tier_max_size": t.get("max_size")}
           for t in reversed(tiers)]
    return out


def shadow_policy(e: dict, s) -> tuple[int, int]:
    """(first, every): shadow a call every `every` calls so that the expected
    overhead (speedup / every) stays below the budget; shadow the first calls
    only when a Python call is cheap."""
    import math

    if s.shadow_budget <= 0:
        return 0, 0
    speedup = max(1.0, float(e.get("speedup") or 1.0))
    every = max(1, math.ceil(speedup / s.shadow_budget))
    first = s.shadow_first if float(e.get("per_call_python_us") or 1e9) <= s.shadow_first_max_us else 0
    return first, every


def install(fn, keys):
    """Return a native dispatcher chain for ``fn`` (or ``fn`` itself on any problem)."""
    try:
        s = settings()
        current = fn
        g = getattr(fn, "__globals__", {})
        # Least frequent specialisation innermost, so the most frequent guard runs first.
        for key in reversed(keys):
            e = _entry(key)
            if e is None:
                continue
            stale = [k for k, v in e.get("constants", {}).items() if k not in g or not strict_equal(g[k], decode(v))]
            if stale:
                log(f"not installing {e['qualname']}: module constants changed ({', '.join(stale)})")
                continue
            problem = _check_external(e, g)
            if problem:
                log(f"not installing {e['qualname']}: {problem}")
                continue
            try:
                loaded = [(te, _load_ext(te)) for te in _tiers(e)]
                if len(loaded) > 1 and not all(hasattr(m, "set_max_size") for _, m in loaded):
                    raise RuntimeError("a tier module has no set_max_size")
            except Exception as ex:  # noqa: BLE001 - a broken tier costs the tiers, not the entry
                if not e.get("tiers"):
                    raise
                log(f"{e['qualname']}: size tiers unavailable ({ex}); using the single best candidate")
                loaded = [(e, _load_ext(e))]
            for te, mod in loaded:
                mod.set_fallback(current)
                mod.set_comparator(strict_equal)
                mod.set_event_handler(partial(_on_event, key, e["qualname"]))
                mod.set_shadow(*shadow_policy(te, s))
                if te.get("tier_max_size") is not None:
                    mod.set_max_size(te["tier_max_size"])
                if len(loaded) > 1 and hasattr(mod, "set_reference"):
                    mod.set_reference(fn)  # shadow-check tiers against Python, not the next tier
                current = mod.dispatch
                ACTIVE.append((key, e["qualname"], mod))
        if current is not fn:
            ORIGINALS[current] = fn
            register_compile_polyfill(current, fn)
        return current
    except Exception as ex:  # noqa: BLE001 - never break the application
        log(f"install failed for {getattr(fn, '__qualname__', fn)}: {ex}")
        return fn


def install_method(cls, name: str, keys) -> None:
    """Replace ``cls.<name>`` by a Cython dispatcher that serves exact instances of ``cls``
    natively and falls back to the original method for subclasses, guard misses and declined
    inputs. Never raises."""
    try:
        import sys

        s = settings()
        # Resolved like attribute lookup: a subclass specialisation wraps the inherited function.
        fn = next((k.__dict__[name] for k in cls.__mro__ if name in k.__dict__), None)
        if not isinstance(fn, types.FunctionType):
            return
        g = sys.modules[cls.__module__].__dict__ if cls.__module__ in sys.modules else fn.__globals__
        current = fn
        for key in reversed(keys):
            e = _entry(key)
            if e is None:
                continue
            stale = [k for k, v in e.get("constants", {}).items() if k not in g or not strict_equal(g[k], decode(v))]
            if stale:
                log(f"not installing {e['qualname']}: module constants changed ({', '.join(stale)})")
                continue
            problem = _check_layers(cls, name, fn, e) or _check_external(e, g)
            stored = {}
            if not problem and e.get("stored"):
                from .cython_candidates import resolve_stored

                stored, problem = resolve_stored(e["stored"])
            if problem:
                log(f"not installing {e['qualname']}: {problem}")
                continue
            mod = _load_ext(e)
            mod.set_fallback(current)
            mod.set_owner(cls)
            if stored:
                mod.set_stored(stored)
            mod.set_comparator(strict_equal)
            mod.set_event_handler(partial(_on_event, key, e["qualname"]))
            mod.set_shadow(*shadow_policy(e, s))
            current = mod.dispatch
            ACTIVE.append((key, e["qualname"], mod))
        if current is not fn:
            setattr(cls, name, current)
    except Exception as ex:  # noqa: BLE001 - never break the application
        log(f"install failed for {getattr(cls, '__qualname__', cls)}.{name}: {ex}")


def _check_external(e: dict, own_g: dict) -> str | None:
    """Bundled functions of other modules: every import binding must still be the analysed
    function, and each such module's helpers and constants unchanged."""
    from .candidates import module_facts, node_hash, sha256, stable_json

    own = os.path.realpath(e["file"])
    for b in e.get("bindings") or []:
        if os.path.realpath(b["file"]) == own:
            g = own_g
        else:
            m = sys.modules.get(b["module"])
            if m is None:
                return f"module {b['module']} not loaded"
            g = m.__dict__
        f = g.get(b["alias"])
        f = ORIGINALS.get(f, f) if getattr(f, "__hash__", None) else f  # a helper RiT already serves natively
        code = getattr(f, "__code__", None)
        if not isinstance(f, types.FunctionType) or f.__qualname__ != b["name"] or \
                os.path.realpath(code.co_filename) != os.path.realpath(b["target_file"]):
            return f"{b['alias']} no longer binds {b['target_module']}.{b['name']}"
    for x in e.get("external") or []:
        facts = module_facts(x["file"])
        if facts is None or any(d not in facts.functions for d in x["deps"]) or sha256(stable_json(
                {d: node_hash(facts.functions[d]) for d in x["deps"]}))[:16] != x["deps_hash"]:
            return f"helpers in {x['module']} changed since optimisation"
        m = sys.modules.get(x["module"])
        g = m.__dict__ if m is not None else None
        if x.get("constants") and g is None:
            return f"module {x['module']} not loaded"
        stale = [c for c, v in x.get("constants", {}).items() if c not in g or not strict_equal(g[c], decode(v))]
        if stale:
            return f"constants of {x['module']} changed ({', '.join(stale)})"
    return None


def _check_layers(cls, name: str, fn, e: dict) -> str | None:
    """For a subclass specialisation, the live MRO must be the analysed one, unchanged: same
    classes in the same order, each with the source, helpers and constants it was validated with
    (the subclass itself and its module were checked by the import-time rewrite)."""
    from .candidates import module_facts, node_hash, sha256, stable_json

    layers = e.get("layers") or []
    if not layers:
        return None
    mro = [k for k in cls.__mro__ if k is not object]
    if len(mro) != len(layers) + 1:
        return "class hierarchy changed"
    if e.get("specialized_from") and fn.__qualname__ != e["specialized_from"]:
        return f"{name} now resolves to {fn.__qualname__}"
    for k, ly in zip(mro[1:], layers):
        if k.__qualname__ != ly["class"] or k.__module__ != ly["module"] and ly["module"] != "__main__":
            return f"MRO changed ({k.__module__}.{k.__qualname__} instead of {ly['module']}.{ly['class']})"
        mod = sys.modules.get(k.__module__)
        f = getattr(mod, "__file__", None)
        facts = module_facts(f) if f else None
        node = next((n for n in facts.tree.body if isinstance(n, ast.ClassDef) and n.name == ly["class"]),
                    None) if facts else None
        if node is None or node_hash(node) != ly["source_hash"]:
            return f"{ly['class']} changed since optimisation"
        if any(d not in facts.functions for d in ly["deps"]) or sha256(stable_json(
                {d: node_hash(facts.functions[d]) for d in ly["deps"]}))[:16] != ly["deps_hash"]:
            return f"helpers of {ly['class']} changed since optimisation"
        g = mod.__dict__
        stale = [c for c, v in ly.get("constants", {}).items() if c not in g or not strict_equal(g[c], decode(v))]
        if stale:
            return f"constants of {ly['module']} changed ({', '.join(stale)})"
    return None


# ---------------------------------------------------------------------------
# torch.compile interoperability
# ---------------------------------------------------------------------------
#
# TorchDynamo cannot trace into an opaque native function: it graph-breaks, and
# with fullgraph=True compilation fails. For every installed native we register
# the original Python function as its Dynamo polyfill (substitute_in_graph), so
# compiled regions trace the Python source (keeping graphs intact and letting
# Inductor optimise it) while eager execution uses the native implementation.
# Registration is deferred until torch._dynamo is imported by the application,
# so RiT never adds torch import cost to programs that do not compile.

_PENDING_POLYFILLS: list = []


def _register_now(dynamo, native, fn) -> None:
    try:
        dynamo.substitute_in_graph(native, can_constant_fold_through=False, skip_signature_check=True)(fn)
    except Exception as ex:  # noqa: BLE001
        log(f"could not register torch.compile polyfill for {getattr(fn, '__qualname__', fn)}: {ex}")


def register_compile_polyfill(native, fn) -> None:
    dyn = sys.modules.get("torch._dynamo")
    if dyn is not None and hasattr(dyn, "substitute_in_graph"):
        _register_now(dyn, native, fn)
        return
    _PENDING_POLYFILLS.append((native, fn))
    if not any(isinstance(f, _DynamoHook) for f in sys.meta_path):
        sys.meta_path.insert(0, _DynamoHook())


class _AfterExecLoader(importlib.abc.Loader):
    def __init__(self, inner, after):
        self.inner, self.after = inner, after

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        module.__spec__.loader = self.inner
        module.__loader__ = self.inner
        self.inner.exec_module(module)
        self.after(module)


class _DynamoHook(importlib.abc.MetaPathFinder):
    """One-shot post-import hook for torch._dynamo."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "torch._dynamo":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            return None

        def after(module):
            if hasattr(module, "substitute_in_graph"):
                while _PENDING_POLYFILLS:
                    _register_now(module, *_PENDING_POLYFILLS.pop())

        spec.loader = _AfterExecLoader(spec.loader, after)
        return spec


# ---------------------------------------------------------------------------
# Import hook
# ---------------------------------------------------------------------------

def compile_rewritten(source: bytes, path: str, filename: str):
    """Compile `source` with natives wired in. The rewritten bytecode is cached in
    RIT_HOME/bytecode (never in __pycache__), keyed by source bytes, active entry
    keys and interpreter, so library modules do not pay a re-parse on every run."""
    import hashlib
    import marshal

    entries = entries_for_file(path)
    h = hashlib.sha256(source)
    h.update(repr(sorted(e["key"] for e in entries)).encode())
    h.update(sys.implementation.cache_tag.encode() + filename.encode())
    cache_file = rit_home() / "bytecode" / (h.hexdigest()[:32] + ".bin")
    try:
        return marshal.loads(cache_file.read_bytes())
    except (OSError, ValueError, EOFError, TypeError):
        pass
    tree = ast.parse(source, filename=path)
    wired = rewrite(tree, path, entries)
    if wired and env_flag("RIT_VERBOSE"):
        log(f"wired {len(wired)} native implementation(s) into {filename}")
    code = compile(tree, filename, "exec", dont_inherit=True)
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(marshal.dumps(code))
        os.replace(tmp, cache_file)
    except OSError:
        pass
    return code


class RitLoader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        return compile_rewritten(self.get_data(self.path), self.path, self.path)


class RitFinder(importlib.abc.MetaPathFinder):
    def __init__(self, modules: dict):
        self.modules = modules  # module name -> file

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.modules:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or not spec.origin or not isinstance(spec.loader, importlib.machinery.SourceFileLoader):
            return None
        if os.path.realpath(spec.origin) != os.path.realpath(self.modules[fullname]):
            return None
        spec.loader = RitLoader(fullname, spec.origin)
        return spec


def install_import_hook() -> None:
    mods = index().get("modules", {})
    if mods and not any(isinstance(f, RitFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, RitFinder(mods))


# ---------------------------------------------------------------------------
# Launching targets
# ---------------------------------------------------------------------------

LAST_MAIN: list = []  # namespaces of the programs run in this process


def run_script(path: str, args: list[str]) -> None:
    import builtins
    import types

    real = os.path.realpath(path)
    absolute = os.path.abspath(path)  # CPython >= 3.9 uses an absolute __file__ for the main script
    sys.argv = [path, *args]
    sys.path.insert(0, os.path.dirname(real))
    source = Path(real).read_bytes()
    code = compile_rewritten(source, real, absolute)
    main = types.ModuleType("__main__")
    main.__dict__.update({"__file__": absolute, "__builtins__": builtins, "__spec__": None, "__loader__": None,
                          "__cached__": None})
    old_main = sys.modules.get("__main__")
    sys.modules["__main__"] = main
    LAST_MAIN.append(main)  # keeps the script's functions alive for the profiler (module globals)
    try:
        exec(code, main.__dict__)
    finally:
        sys.modules["__main__"] = old_main  # type: ignore[assignment]


def run_module(name: str, args: list[str]) -> None:
    import runpy

    sys.argv = [name, *args]
    sys.path.insert(0, os.getcwd())
    # A -m target that has entries must be loaded through RitLoader as well.
    mods = index().get("modules", {})
    if name in mods:
        install_import_hook()
    # runpy returns a copy of the module's globals: kept, so its functions outlive the run.
    LAST_MAIN.append(runpy.run_module(name, run_name="__main__", alter_sys=True))


def runtime_stats() -> list[dict]:
    out = []
    for key, qual, mod in ACTIVE:
        try:
            st = dict(mod.stats())
        except Exception:  # noqa: BLE001
            continue
        st.update({"key": key, "qualname": qual})
        out.append(st)
    return out


def record_run(profile_dir: Path, mode: str, wall: float, exit_code: int) -> None:
    rec = {"t": time.time(), "mode": mode, "wall": wall, "exit": exit_code, "natives": runtime_stats(),
           "events": EVENTS}
    try:
        profile_dir.mkdir(parents=True, exist_ok=True)
        with open(profile_dir / "runs.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError:
        pass
    if env_flag("RIT_STATS") and rec["natives"]:
        for st in rec["natives"]:
            log(f"{st['qualname']}: {st['calls']} calls, {st['native_ok']} native, "
                f"{st['guard_fallbacks']} guard fallbacks, {st['runtime_fallbacks']} runtime fallbacks, "
                f"{st['panics']} panics, {st['shadow_checks']} shadow checks"
                f"{', %d size declines' % st['size_declines'] if st.get('size_declines') else ''}"
                f"{' (DEOPTIMISED)' if st['disabled'] else ''}")


__all__ = ["install", "install_import_hook", "run_script", "run_module", "rewrite", "rit_home", "atexit"]
