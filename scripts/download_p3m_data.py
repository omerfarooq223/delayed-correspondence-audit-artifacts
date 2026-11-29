"""Resume official SSC source/validation downloads with bounded requests and checksums."""

import gzip
import hashlib
import json
import shutil
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("data/p3m")
FILES = {
    "ssc_train": (1189043998, "cc61f72a5a5b6d564a3cfdbc75dadcc5"),
    "ssc_valid": (155548348, "555645b13e15fe270fbfe39cb763f805"),
}


def file_digest(path, algorithm="sha256"):
    with path.open("rb") as source:
        return hashlib.file_digest(source, algorithm).hexdigest()


def download(name, size, expected):
    url = f"https://zenkelab.org/datasets/ssc/{name}.h5.gz"
    archive = ROOT / f"{name}.h5.gz"
    target = ROOT / f"{name}.h5"

    def fetch(i):
        start, end = size * i // 12, size * (i + 1) // 12 - 1
        path = ROOT / f"{name}.range-{i:02d}"
        failures = 0
        while True:
            have = path.stat().st_size if path.exists() else 0
            assert have <= end - start + 1
            if have == end - start + 1:
                return path
            first = start + have
            last = min(end, first + 8 * 1024 * 1024 - 1)
            request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    assert response.status == 206
                    assert response.headers["Content-Range"].startswith(f"bytes {first}-{last}/")
                    with path.open("ab") as out:
                        shutil.copyfileobj(response, out)
                assert path.stat().st_size == have + last - first + 1
                failures = 0
            except (OSError, urllib.error.URLError):
                failures += 1
                if failures >= 5:
                    raise

    if not archive.exists():
        with ThreadPoolExecutor(max_workers=8) as pool:
            parts = list(pool.map(fetch, range(12)))
        temporary = ROOT / f"{name}.assembled"
        with temporary.open("wb") as out:
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, out)
        assert temporary.stat().st_size == size
        assert file_digest(temporary, "md5") == expected
        temporary.rename(archive)
    assert archive.stat().st_size == size and file_digest(archive, "md5") == expected
    if not target.exists():
        temporary = ROOT / f"{name}.extracting"
        with gzip.open(archive, "rb") as source, temporary.open("wb") as out:
            shutil.copyfileobj(source, out)
        temporary.rename(target)
    result = {
        "url": url,
        "license": "CC BY 4.0",
        "bytes": size,
        "published_md5": expected,
        "archive_sha256": file_digest(archive),
        "extracted_sha256": file_digest(target),
    }
    for part in ROOT.glob(f"{name}.range-*"):
        part.unlink()
    return result


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    provenance = {name: download(name, *spec) for name, spec in FILES.items()}
    Path("experiments/p3m/data_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))
