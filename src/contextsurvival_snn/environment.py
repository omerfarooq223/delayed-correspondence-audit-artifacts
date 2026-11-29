"""Report hardware capabilities and execute tiny tensor checks; never train a model."""

import argparse
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import torch


def tensor_smoke_test(device: str) -> dict[str, object]:
    """Check device allocation, matrix multiplication and automatic differentiation."""
    try:
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device, requires_grad=True)
        y = (x @ x.T).sum()
        y.backward()
        value = y.detach().cpu().item()
        gradient = x.grad.detach().cpu().tolist()
        if value != 52.0 or gradient != [[8.0, 12.0], [8.0, 12.0]]:
            raise RuntimeError(f"Unexpected result: value={value}, gradient={gradient}")
        return {"passed": True, "value": value, "gradient": gradient}
    except Exception as exc:
        return {"passed": False, "error": f"{type(exc).__name__}: {exc}"}


def collect_environment() -> dict[str, object]:
    """Separate build support, runtime availability, and actual operation success."""
    cuda = torch.cuda.is_available()
    mps = torch.backends.mps.is_available()
    devices = {
        "cpu": {"built": True, "available": True},
        "cuda": {"built": torch.backends.cuda.is_built(), "available": cuda},
        "mps": {"built": torch.backends.mps.is_built(), "available": mps},
    }
    for name, info in devices.items():
        info["smoke_test"] = tensor_smoke_test(name) if info["available"] else None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {name: version(name) for name in ("contextsurvival-snn", "torch", "numpy")},
        "cuda_runtime": torch.version.cuda,
        "cuda_device_names": [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ],
        "devices": devices,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "note": "Basic tensor checks only; future model compatibility and speed are unverified.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Also write the report as JSON")
    args = parser.parse_args()
    report = collect_environment()
    payload = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
    print(payload)
    if any(
        info["available"] and not info["smoke_test"]["passed"]
        for info in report["devices"].values()
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
