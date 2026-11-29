"""Fetch only official SHD train, verify published MD5, never fetch test data."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://zenkelab.org/datasets/shd/shd_train.h5.gz"
SIZE = 130839480
MD5 = "d47c9825dee33347913e8ce0f2be08b0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data/p3"))
    args = parser.parse_args()
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "shd_train.h5.gz"
    target = root / "shd_train.h5"
    if target.exists():
        raise FileExistsError("Refusing to replace an existing extracted dataset")
    start = time.monotonic()

    def fetch(i):
        a, b = SIZE * i // 12, SIZE * (i + 1) // 12 - 1
        part = root / f"shd_train.range-{i:02d}"
        request = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b}"})
        with urllib.request.urlopen(request, timeout=90) as response, part.open("xb") as f:
            if response.status != 206:
                raise RuntimeError("Official server did not honor byte range")
            while chunk := response.read(2**18):
                if time.monotonic() - start > 1200:
                    raise TimeoutError("Frozen download limit reached")
                f.write(chunk)
        if part.stat().st_size != b - a + 1:
            raise RuntimeError("Incomplete byte range")
        return part

    if not archive.exists():
        with ThreadPoolExecutor(max_workers=12) as pool:
            parts = list(pool.map(fetch, range(12)))
        with archive.open("xb") as f:
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, f)
    raw = archive.read_bytes()
    if len(raw) != SIZE or hashlib.md5(raw).hexdigest() != MD5:
        raise RuntimeError("Official archive size/MD5 mismatch; no extraction")
    with gzip.open(archive, "rb") as source, target.open("xb") as f:
        shutil.copyfileobj(source, f)
    provenance = {
        "url": URL,
        "license": "CC BY 4.0",
        "md5": MD5,
        "archive_sha256": hashlib.sha256(raw).hexdigest(),
        "elapsed_seconds": time.monotonic() - start,
    }
    (root / "download_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
