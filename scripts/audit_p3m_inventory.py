"""Define source/validation/new held-out SSC speakers before fitting any model."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from audit_p3l_inventory import fingerprint
from run_p3f_snn import digest

ROOT = Path("experiments/p3m")


def bucket(prefix, speaker, count):
    return int(hashlib.sha256((prefix + ":" + speaker).encode()).hexdigest(), 16) % count


def speaker_ids(source):
    return np.array(
        [s.decode() if isinstance(s, bytes) else str(s) for s in source["extra/speaker"][:]]
    )


def select(records, prefix, cap):
    return sorted(records, key=lambda i: hashlib.sha256(f"{prefix}:{i}".encode()).hexdigest())[:cap]


def audit():
    provenance = json.loads((ROOT / "data_provenance.json").read_text())
    for name, entry in provenance.items():
        assert digest(f"data/p3m/{name}.h5") == entry["extracted_sha256"]
    with h5py.File("data/p3l/ssc_test.h5", "r") as old:
        old_speakers = set(speaker_ids(old))
        old_fingerprints = {
            fingerprint(old, i) for i in np.flatnonzero(np.isin(old["labels"][:], (0, 1)))
        }
    result = {
        "groups": {"development": {}, "validation": {}, "heldout": {}},
        "source": {},
        "metadata_only": True,
    }
    fingerprints = set()
    with h5py.File("data/p3m/ssc_train.h5", "r") as train:
        speakers = speaker_ids(train)
        training_speakers = set(speakers)
        assert not training_speakers.intersection(old_speakers), (
            "official train/test speaker overlap"
        )
        keys = [s.decode() if isinstance(s, bytes) else str(s) for s in train["extra/keys"][:]]
        assert keys[:2] == ["zero", "one"]
        records = np.flatnonzero(np.isin(train["labels"][:], (0, 1))).tolist()
        held = [i for i in records if bucket("reserve", speakers[i], 4) == 0]
        held_counts = {s: sum(speakers[i] == s for i in held) for s in sorted(set(speakers[held]))}
        held_assignment = {}
        totals = [0] * 8
        for speaker, count in sorted(held_counts.items(), key=lambda item: (-item[1], item[0])):
            group = min(range(8), key=lambda g: (totals[g], g))
            held_assignment[speaker] = group
            totals[group] += count
        development = [i for i in records if bucket("reserve", speakers[i], 4) != 0]
        source_records = select(development, "source", 384)
        assert len(source_records) == 384
        source_set = set(source_records)
        result["source"] = {
            "dataset": "ssc_train",
            "records": source_records,
            "speakers": sorted(set(speakers[source_records])),
            "probe_records": source_records[:32],
        }
        for i in source_records:
            fp = fingerprint(train, i)
            assert fp not in fingerprints and fp not in old_fingerprints
            fingerprints.add(fp)
        for partition, candidates, count, prefix, cap in (
            ("development", [i for i in development if i not in source_set], 4, "development", 384),
            ("heldout", held, 8, "test", 256),
        ):
            for group in range(count):
                ids = select(
                    [
                        i
                        for i in candidates
                        if (
                            held_assignment[speakers[i]]
                            if partition == "heldout"
                            else bucket(prefix, speakers[i], count)
                        )
                        == group
                    ],
                    "record",
                    cap,
                )
                assert len(ids) >= 128, (partition, group, len(ids))
                for i in ids:
                    fp = fingerprint(train, i)
                    assert fp not in fingerprints and fp not in old_fingerprints
                    fingerprints.add(fp)
                result["groups"][partition][str(group)] = {
                    "dataset": "ssc_train",
                    "records": ids,
                    "speakers": sorted(set(speakers[ids])),
                    "record_count": len(ids),
                }
    with h5py.File("data/p3m/ssc_valid.h5", "r") as validation:
        speakers = speaker_ids(validation)
        labels = validation["labels"][:]
        records = [
            i
            for i in np.flatnonzero(np.isin(labels, (0, 1))).tolist()
            if speakers[i] not in training_speakers and speakers[i] not in old_speakers
        ]
        for group in range(4):
            ids = select(
                [i for i in records if bucket("validation", speakers[i], 4) == group], "record", 256
            )
            assert len(ids) >= 128, ("validation", group, len(ids))
            for i in ids:
                fp = fingerprint(validation, i)
                assert fp not in fingerprints and fp not in old_fingerprints
                fingerprints.add(fp)
            result["groups"]["validation"][str(group)] = {
                "dataset": "ssc_valid",
                "records": ids,
                "speakers": sorted(set(speakers[ids])),
                "record_count": len(ids),
            }
    sets = {
        part: set(s for spec in groups.values() for s in spec["speakers"])
        for part, groups in result["groups"].items()
    }
    assert not sets["development"].intersection(sets["heldout"])
    assert not sets["validation"].intersection(training_speakers | old_speakers)
    result["selected_raw_fingerprints_checked"] = len(fingerprints)
    result["exact_overlap_count"] = 0
    return result


if __name__ == "__main__":
    with (ROOT / "inventory.json").open("x") as out:
        json.dump(audit(), out, indent=2)
        out.write("\n")
