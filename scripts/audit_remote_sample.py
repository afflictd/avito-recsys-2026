"""Check real feed schemas using bounded HTTP ranges of the official ZIP.

Reads one Parquet shard per split and small embedding metadata. Does not download
embedding tables, train models, or estimate quality. ZIP CRCs are checked for all
members read. The first feeds in one shard are not a representative validation set.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import urllib.request
from zipfile import ZipFile

DEFAULT_URL = "https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip"


class RangeReader(io.RawIOBase):
    def __init__(self, url, max_bytes=128 * 2**20):
        self.url, self.max_bytes = url, max_bytes
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers.get("ETag")
        self.pos = self.received = self.requests = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError("Invalid seek mode")
        target = offset + (0 if whence == 0 else self.pos if whence == 1 else self.size)
        if target < 0:
            raise ValueError("Negative seek")
        self.pos = target
        return self.pos

    def read(self, size=-1):
        size = min(max(0, self.size - self.pos), size if size >= 0 else self.size)
        if size <= 0:
            return b""
        if size > 32 * 2**20 or self.received + size > self.max_bytes:
            raise ValueError("HTTP byte budget exceeded; full archive download is disabled")
        start = self.pos
        headers = {"Range": f"bytes={start}-{start + size - 1}"}
        if self.etag:
            headers["If-Match"] = self.etag
        request = urllib.request.Request(self.url, headers=headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            expected = f"bytes {start}-{start + size - 1}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError("Server did not honor the requested HTTP range")
            content = response.read(size + 1)
        if len(content) != size:
            raise ValueError("Incorrect HTTP range length")
        self.received += size
        self.requests += 1
        self.pos += size
        return content


def audit(url, max_feeds=8, max_bytes=128 * 2**20):
    import numpy as np
    import pyarrow.parquet as pq
    from avito_recsys.data import validate_feed

    remote = RangeReader(url, max_bytes)
    report = {"source_url": url, "source_etag": remote.etag, "archive_bytes": remote.size,
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "synthetic": False,
              "quality_measured": False, "embedding_values_checked": False, "splits": {}}
    with ZipFile(remote) as archive:
        for split in ("train", "val", "test"):
            prefix = f"competition/{split}/"
            parts = sorted(i.filename for i in archive.infolist()
                           if i.filename.startswith(prefix + "impressions/part-") and i.filename.endswith(".parquet"))
            meta = json.loads(archive.read(prefix + "item_embeddings/data.meta"))
            if meta["dtype"] != "int8" or meta["shape"][1] != 128 or meta["order"] != "C":
                raise ValueError("Unexpected embedding metadata")
            member = archive.getinfo(parts[0])
            if member.file_size > 32 * 2**20 or member.compress_size > 32 * 2**20:
                raise ValueError("First shard exceeds the small-data budget")
            parquet = pq.ParquetFile(io.BytesIO(archive.read(member)))
            batch = next(parquet.iter_batches(batch_size=max_feeds, use_threads=False))
            feeds = batch.to_pylist()
            for feed in feeds:
                validate_feed(feed)
                if ("target" in feed) != (split != "test") or ("pos" in feed) != (split == "train"):
                    raise ValueError("Unexpected split-specific target/position columns")
                for key in ("item_id__embedding_idx", "history__item_id__embedding_idx"):
                    indices = np.asarray(feed[key])
                    if (indices < -1).any() or (indices >= meta["shape"][0]).any():
                        raise ValueError("Embedding index outside the split-specific table")
            report["splits"][split] = {
                "source_shard": parts[0], "source_shard_bytes": member.file_size,
                "source_shard_feeds": parquet.metadata.num_rows, "checked_feeds": len(feeds),
                "checked_candidates": sum(len(f["item_id"]) for f in feeds),
                "timestamp_min": min(f["timestamp"] for f in feeds),
                "timestamp_max": max(f["timestamp"] for f in feeds),
                "embedding_shape": meta["shape"], "schema_valid": True,
            }
    report.update(http_transfer_bytes=remote.received, http_range_requests=remote.requests)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--max-feeds", type=int, default=8)
    parser.add_argument("--max-download-mb", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.max_feeds < 1 or args.max_feeds > 64 or args.max_download_mb < 1:
        parser.error("Use 1..64 feeds per split and a positive download budget")
    if args.output.exists():
        raise FileExistsError(args.output)
    report = audit(args.url, args.max_feeds, args.max_download_mb * 2**20)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
