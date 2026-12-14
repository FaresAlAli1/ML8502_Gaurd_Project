"""Verify the public numerical release with Python 3.12. No network or GPU."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def verify(path, expected):
    if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def run(*args, cwd=ROOT):
    subprocess.run([sys.executable, "-B", *args], cwd=cwd, check=True)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run with Python assertions enabled.")
    pins = json.loads((ROOT / "data/checksums.json").read_text())
    for name, digest in pins.items():
        verify(name, digest)
    run("-m", "unittest", "discover", "-s", "tests", "-p", "test_submission.py", cwd=ROOT / "study")
    run("-m", "unittest", "discover", "-s", "tests", "-p", "test_metrics_and_verify.py", cwd=ROOT / "study")
    run("study/audit.py")
    run("legacy/replay.py", "results/legacy")
    reference = json.loads((ROOT / "data/reference.json").read_text())
    verify("results/legacy/e1-full.json", reference["e1-full.json"])
    print(f"Verified {len(pins)} input files, 44 primary pairs, 36 AgentDyn configurations and the shell control.")
    print("See results/SUMMARY.md and results/contrasts.json.")
