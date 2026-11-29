"""Fetch the two authorized independent-evaluation archives with official MD5 checks."""

import gzip
import hashlib
import json
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FILES = {
    "shd_test": ("shd", 38137408, "3062a80ec0c5719404d5b02e166543b1"),
    "ssc_test": ("ssc", None, "e3cf5aa4524459b8e5141b9b34a9e759"),
}
ROOT = Path("data/p3l")


def download(name, directory, size, expected):
    url = f"https://zenkelab.org/datasets/{directory}/{name}.h5.gz"
    if size is None:
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=60) as response:
            size = int(response.headers["Content-Length"])
    archive = ROOT / f"{name}.h5.gz"
    target = ROOT / f"{name}.h5"

    def fetch(i):
        start, end = size * i // 12, size * (i + 1) // 12 - 1
        path = ROOT / f"{name}.range-{i:02d}"
        if path.exists() and path.stat().st_size == end - start + 1:
            return path
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(request, timeout=120) as response, path.open("wb") as out:
            assert response.status == 206
            assert response.headers["Content-Range"].startswith(f"bytes {start}-{end}/")
            shutil.copyfileobj(response, out)
        assert path.stat().st_size == end - start + 1
        return path

    if not archive.exists():
        with ThreadPoolExecutor(max_workers=12) as pool:
            parts = list(pool.map(fetch, range(12)))
        with archive.open("xb") as out:
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, out)
    raw = archive.read_bytes()
    assert len(raw) == size and hashlib.md5(raw).hexdigest() == expected
    if not target.exists():
        with gzip.open(archive, "rb") as source, target.open("xb") as out:
            shutil.copyfileobj(source, out)
    result = {
        "url": url,
        "license": "CC BY 4.0",
        "bytes": size,
        "published_md5": expected,
        "archive_sha256": hashlib.sha256(raw).hexdigest(),
        "extracted_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }
    for part in ROOT.glob(f"{name}.range-*"):
        part.unlink()
    return result


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    provenance = {name: download(name, *spec) for name, spec in FILES.items()}
    Path("experiments/p3l/data_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))
