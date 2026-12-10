"""Run existing CPU checks in a fresh process and save evidence to a new directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", MPLBACKEND="Agg",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               MPLCONFIGDIR=str(out / "matplotlib"), HF_HOME=str(out / "hf-cache"),
               TEMP=str(out / "temp"), TMP=str(out / "temp"))
    (out / "temp").mkdir()
    command = [sys.executable, "-I", "-X", "utf8", "-B", "-m", "unittest", "discover", "-s", "tests", "-v"]
    try:
        result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=600)
        evidence = dict(command=command, exit_code=result.returncode,
                        stdout=result.stdout, stderr=result.stderr)
    except subprocess.TimeoutExpired:
        evidence = dict(command=command, exit_code=124, error="Test process exceeded 600 seconds")
    (out / "results.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(evidence.get("stdout", ""), end="")
    print(evidence.get("stderr", ""), end="", file=sys.stderr)
    return evidence["exit_code"]

if __name__ == "__main__":
    raise SystemExit(main())
