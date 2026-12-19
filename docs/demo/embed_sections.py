"""Embed documentation sections with the pure-Python embedder (no numpy).

Without numpy, hf-docsearch embeds only queries: a locally built library gets no section vectors
because pure Python is too slow for thousands of sections. This measures that path.

    python bench/embed_sections.py [N]
"""
import hashlib
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hf_docsearch import embed, net  # noqa: E402


def sections(n):
    db = sqlite3.connect(f"file:{net.cache_dir() / 'index.sqlite3'}?mode=ro", uri=True)
    rows = db.execute("SELECT p.md, s.hpath, s.start, s.leaf_end FROM sections s JOIN pages p ON p.id = s.page_id "
                      "ORDER BY s.id LIMIT ?", (n,)).fetchall()
    return [embed.section_text(hpath, md[start:end]) for md, hpath, start, end in rows]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    texts = sections(n)
    m = embed.model()
    t0 = time.perf_counter()
    recs = [embed.quantize(v) if (v := m.embed(t)) else b"" for t in texts]
    dt = time.perf_counter() - t0
    h = hashlib.sha256(b"".join(recs)).hexdigest()[:16]
    print(f"{len(texts)} sections, {sum(1 for r in recs if r)} vectors, sha256 {h}")
    print(f"embed seconds {dt:.2f} ({1000 * dt / len(texts):.2f} ms/section)", file=sys.stderr)


if __name__ == "__main__":
    main()
