# Protocol snapshot and baseline repeat manifest

The seven-arm design protocol is restored byte for byte to the original content so design_freeze.json remains reproducible. The pre-confirmation version that additionally specified the matched zero-query GeneralUPM baseline is preserved in baseline_protocol_snapshot.md. Its bytes match the protocol hash in the original baseline_freeze.json.

The initial baseline runner and freeze remain recoverable in commit 39cfde7. The repeat runner changes only the calibration manifest filename to baseline_repeat_freeze.json, whose paths include the preserved baseline protocol snapshot. This resolves the file-path conflict caused by appending the extra baseline to an already frozen protocol. It changes no data, model, selector, rate, metric or threshold. A byte-identical baseline rerun verifies the metadata-only change. These records and final choices are committed before any reserved-group model outcome.
