"""Run the dynamic-admission experiments."""

from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    directory = Path(__file__).resolve().parent / "dynamic"
    subprocess.run([sys.executable, "-u", "run_experiments.py"], cwd=directory, check=True)
