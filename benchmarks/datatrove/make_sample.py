"""Stream one Common Crawl WARC and keep only its first N HTTP response records.

The full WARC (~1 GB) is never written to disk: we read it from stdin and stop
as soon as we have enough records.

    curl -sS https://data.commoncrawl.org/<warc path> | python make_sample.py OUT.warc.gz N
"""

import sys

from warcio.archiveiterator import ArchiveIterator
from warcio.warcwriter import WARCWriter


def main() -> None:
    out_path, wanted = sys.argv[1], int(sys.argv[2])
    responses = 0
    with open(out_path, "wb") as out:
        writer = WARCWriter(out, gzip=True)
        for record in ArchiveIterator(sys.stdin.buffer):
            writer.write_record(record)
            if record.rec_type == "response":
                responses += 1
                if responses >= wanted:
                    break
    print(f"wrote {responses} response records to {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
