"""FineWeb stage 1 (base filtering), run locally on a WARC sample.

Ported from datatrove's examples/fineweb.py with the smallest possible changes:
the SlurmPipelineExecutor becomes a single in-process LocalPipelineExecutor (so RiT
can intercept the library), and S3 paths become local ones. The pipeline steps and
their arguments are unchanged. MinHash dedup (stages 2-4) is out of scope.

    python fineweb_local.py [WARC_DIR] [OUT_DIR]

Prints a summary plus a checksum of the kept documents so runs can be compared.
"""

import gzip
import hashlib
import multiprocessing
import shutil
import sys
import time
from pathlib import Path

from datatrove.executor.local import LocalPipelineExecutor
from datatrove.pipeline.extractors import Trafilatura
from datatrove.pipeline.filters import (
    C4QualityFilter,
    FineWebQualityFilter,
    GopherQualityFilter,
    GopherRepetitionFilter,
    LanguageFilter,
    URLFilter,
)
from datatrove.pipeline.readers import WarcReader
from datatrove.pipeline.writers.jsonl import JsonlWriter

HERE = Path(__file__).resolve().parent
DUMP_TO_PROCESS = "CC-MAIN-2023-50"


def main() -> None:
    # datatrove runs Trafilatura in a child process (ExtractorSandbox). FineWeb ran on Linux,
    # where that child is forked; macOS defaults to "spawn", which fails to pickle the extractor.
    multiprocessing.set_start_method("fork")
    warc_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "out"
    shutil.rmtree(out, ignore_errors=True)
    filtering = out / "base_processing"

    executor = LocalPipelineExecutor(
        pipeline=[
            WarcReader(
                str(warc_dir),
                glob_pattern="*.warc.gz",
                default_metadata={"dump": DUMP_TO_PROCESS},
            ),
            URLFilter(exclusion_writer=JsonlWriter(f"{filtering}/removed/1_url/{DUMP_TO_PROCESS}")),
            Trafilatura(favour_precision=True),
            LanguageFilter(
                exclusion_writer=JsonlWriter(
                    f"{filtering}/2_non_english/",
                    output_filename="${language}/" + DUMP_TO_PROCESS + "/${rank}.jsonl.gz",
                )
            ),
            GopherRepetitionFilter(
                exclusion_writer=JsonlWriter(f"{filtering}/removed/3_gopher_rep/{DUMP_TO_PROCESS}")
            ),
            GopherQualityFilter(
                exclusion_writer=JsonlWriter(f"{filtering}/removed/4_gopher_qual/{DUMP_TO_PROCESS}")
            ),
            C4QualityFilter(
                filter_no_terminal_punct=False,
                exclusion_writer=JsonlWriter(f"{filtering}/removed/5_c4/{DUMP_TO_PROCESS}"),
            ),
            FineWebQualityFilter(
                exclusion_writer=JsonlWriter(f"{filtering}/removed/6_fineweb_qual/{DUMP_TO_PROCESS}")
            ),
            JsonlWriter(f"{filtering}/output/{DUMP_TO_PROCESS}"),
        ],
        tasks=1,
        workers=1,
        logging_dir=str(out / "logs"),
    )
    t0 = time.perf_counter()
    executor.run()
    elapsed = time.perf_counter() - t0

    # Deterministic summary: document counts per stage + hash of the kept output.
    def count(path: Path) -> int:
        return sum(sum(1 for _ in gzip.open(f, "rt")) for f in sorted(path.rglob("*.jsonl.gz")))

    print(f"elapsed {elapsed:.2f}s")
    for name in ["removed/1_url", "2_non_english", "removed/3_gopher_rep", "removed/4_gopher_qual",
                 "removed/5_c4", "removed/6_fineweb_qual", "output"]:
        print(f"{name:24s} {count(filtering / name)}")
    digest = hashlib.sha256()
    for f in sorted((filtering / "output").rglob("*.jsonl.gz")):
        digest.update(gzip.open(f).read())
    print("output sha256", digest.hexdigest()[:16])


if __name__ == "__main__":
    main()
