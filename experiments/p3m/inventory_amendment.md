# Pre-model inventory amendment

The original fixed speaker-hash grouping hit its declared stop. The frozen minimum was 128 recordings per stream; one held-out stream had 103. The initial stop and traceback are preserved. No P3M model outcome had been computed.

The fixed reserved pool has 1,381 binary recordings. Keep that pool, all speaker exclusions, the 128-record minimum and the eight-stream design. Assign whole held-out speakers by decreasing eligible recording count, with lexicographic speaker ID ties. Place each speaker into the stream with the fewest current recordings, breaking ties by smaller stream index. This metadata-only rule gives stream totals 173,173,173,173,173,172,172,172. No predicted loss, accuracy or spike-derived feature is used to choose groups.

This amendment supersedes only the original held-out SHA256("test:"+speaker_id) modulo 8 assignment. Development/validation rules, source data, labels, model, rate grid, effect thresholds and all later stopping conditions are unchanged. The amended mapping and implementation must be committed before source fitting. The original design remains a failed inventory preflight, with no failed model outcome erased or relabelled.
