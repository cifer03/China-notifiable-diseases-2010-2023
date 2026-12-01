"""Rebuild manuscript figures and the appendix from the reference inputs."""
from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    invalid = []
    for line in (ROOT / "INPUTS.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            invalid.append(name)
    if invalid:
        sys.exit("Missing or modified reference inputs:\n" + "\n".join(invalid))
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, "plot/draw.py"], cwd=ROOT, env=env, check=True)
    subprocess.run([sys.executable, "plot/provincial_changes.py"], cwd=ROOT, env=env, check=True)
    shutil.copyfile(ROOT / "plot/figure3_fitted_values.csv",
                    ROOT / "Appendix/Table_S11_fitted_seasonal_profiles.csv")
    subprocess.run([sys.executable, "make_appendix.py"], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
