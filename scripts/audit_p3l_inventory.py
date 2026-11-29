"""Freeze independent test groups and rule out exact raw-record overlap."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from run_p3f_snn import digest

ROOT = Path("experiments/p3l")


def fingerprint(source, i):
    value = hashlib.sha256()
    for field in ("times", "units"):
        array = np.asarray(source[f"spikes/{field}"][i])
        value.update(array.astype("<f8" if field == "times" else "<i8").tobytes())
    return value.hexdigest()


def audit():
    provenance = json.loads((ROOT / "data_provenance.json").read_text())
    for name, entry in provenance.items():
        assert digest(f"data/p3l/{name}.h5") == entry["extracted_sha256"]
    with h5py.File("data/p3/shd_train.h5", "r") as train:
        training_speakers = set(map(int, train["extra/speaker"][:]))
        training_fingerprints = {fingerprint(train, i) for i in range(len(train["labels"]))}
    groups = {}
    all_test_fingerprints = set()
    inventories = {}
    for name in ("shd_test", "ssc_test"):
        with h5py.File(f"data/p3l/{name}.h5", "r") as source:
            labels = source["labels"][:]
            speakers = source["extra/speaker"][:]
            if name == "ssc_test":
                speakers = np.asarray(
                    [s.decode() if isinstance(s, bytes) else str(s) for s in speakers]
                )
            keys = [v.decode() if isinstance(v, bytes) else str(v) for v in source["extra/keys"][:]]
            classes = (0, 1) if name == "shd_test" else (keys.index("zero"), keys.index("one"))
            assert len(labels) == len(speakers)
            eligible = np.flatnonzero(np.isin(labels, classes)).tolist()
            inventories[name] = {
                "keys": keys,
                "classes": list(map(int, classes)),
                "binary_record_count": len(eligible),
                "speaker_inventories": {
                    str(s): int(np.sum(np.isin(labels, classes) & (speakers == s)))
                    for s in sorted(set(speakers.tolist()))
                },
            }
            if name == "shd_test":
                unseen = sorted(set(map(int, speakers)) - training_speakers)
                assert unseen == [4, 5], unseen
                buckets = {str(s): [i for i in eligible if int(speakers[i]) == s] for s in unseen}
            else:
                buckets = {str(g): [] for g in range(8)}
                for i in eligible:
                    group = int(hashlib.sha256(str(speakers[i]).encode()).hexdigest(), 16) % 8
                    buckets[str(group)].append(i)
            groups[name] = {}
            assigned_speakers = set()
            for group, records in buckets.items():
                minimum = 48 if name == "shd_test" else 80
                assert len(records) >= minimum, (name, group, len(records))
                records = sorted(
                    records, key=lambda i: hashlib.sha256(str(i).encode()).hexdigest()
                )[:256]
                record_speakers = sorted(set(speakers[i].item() for i in records))
                assert not assigned_speakers.intersection(record_speakers)
                assigned_speakers.update(record_speakers)
                fingerprints = [fingerprint(source, i) for i in records]
                assert len(set(fingerprints)) == len(fingerprints), "within-stream duplicates"
                assert not training_fingerprints.intersection(fingerprints), "SHD training overlap"
                assert not all_test_fingerprints.intersection(fingerprints), "test stream overlap"
                all_test_fingerprints.update(fingerprints)
                groups[name][group] = {
                    "records": records,
                    "speakers": record_speakers,
                    "record_count": len(records),
                    "eligible_before_cap": len(buckets[group]),
                    "fingerprints": fingerprints,
                    "class_counts": {str(c): int(np.sum(labels[records] == c)) for c in classes},
                }
    return {
        "groups": groups,
        "inventories": inventories,
        "exact_overlap_count": 0,
        "overlap_scope": (
            "Selected test recordings versus SHD training records and other selected test groups"
        ),
        "metadata_only": True,
    }


if __name__ == "__main__":
    result = audit()
    path = ROOT / "inventory.json"
    with path.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    for dataset, groups in result["groups"].items():
        print(dataset, {k: (v["record_count"], len(v["speakers"])) for k, v in groups.items()})
