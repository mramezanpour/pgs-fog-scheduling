"""Check the supplied experiment results and regression tests."""

from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    subprocess.run(
        [sys.executable, "check_results.py"], cwd=root / "dynamic", check=True
    )
