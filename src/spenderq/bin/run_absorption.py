#!/usr/bin/env python3
"""Run absorption.py for a given case and mode.

   python bin/run_absorption.py <case_dir> <mode>
   python bin/run_absorption.py --check

<case_dir> contains the quasar CSV. <mode> is "individual" or "ratios".
ABSORPTION_DIR is the DR16Q directory that contains absorption.py.
--check imports the packages that script needs, then exits.
"""

import argparse
import csv
import importlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ABSORPTION_DIR = Path(os.environ.get("ABSORPTION_DIR", "/Users/mg/Documents/Projects/DR16Q/ABSORPTION"))
REQUIREMENTS = Path(__file__).resolve().parents[3] / "requirements-absorption.in"

MODES = {
    "individual": ("{name}_recon_norm_individual.csv", "recon_norm_individual"),
    "ratios": ("{name}_recon_ratios_norm.csv", "recon_norm_ratios"),
}

def absorption_imports() -> list[str]:
    """Pip names in requirements-absorption.in. Each one is also the import name."""
    names = []
    for line in REQUIREMENTS.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            names.append(line.split(">=")[0].split("==")[0].split("[")[0].strip())
    return names


def missing_absorption_imports() -> list[str]:
    missing = []
    for name in absorption_imports():
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    return missing


def resolve(case_dir: Path, mode: str) -> tuple[Path, Path]:
    case_dir = case_dir.resolve()
    csv_name, norm_name = MODES[mode]
    csv_path = case_dir / csv_name.format(name=case_dir.name)
    norm_dir = case_dir / norm_name
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    if not norm_dir.is_dir():
        raise FileNotFoundError(norm_dir)
    return csv_path, norm_dir

def find_spectrum(case_dir: Path, norm_dir: Path, name: str) -> Path:
    """The spectrum file in the mode directory, or the quasar passed folder when it was moved there."""
    direct = norm_dir / name
    if direct.is_file():
        return direct
    matches = [path for path in case_dir.rglob(name) if path.is_file()]
    if not matches:
        raise FileNotFoundError(name)
    matches.sort(key=lambda path: (path.parent.name != "passed-success-criteria", str(path)))
    return matches[0]


def spectrum_dir(case_dir: Path, csv_path: Path, norm_dir: Path):
    """Directory absorption.py should read. A temp dir of links when some files were moved."""
    with csv_path.open(newline="", encoding="utf-8") as fh:
        names = [row["NORM SPECTRA FILE NAME"].strip() for row in csv.DictReader(fh)]
    if all((norm_dir / name).is_file() for name in names):
        return norm_dir, None
    temp = tempfile.TemporaryDirectory()
    root = Path(temp.name)
    for name in names:
        (root / name).symlink_to(find_spectrum(case_dir, norm_dir, name))
    return root, temp


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Import absorption.py's packages, then exit.")
    parser.add_argument("case_dir", nargs="?", type=Path)
    parser.add_argument("mode", nargs="?", choices=MODES)
    args = parser.parse_args()
    missing = missing_absorption_imports()
    if missing:
        print("Missing packages for absorption.py: " + ", ".join(missing))
        print('Install them with: pip install -e ".[absorption]"')
        return 1
    if args.check:
        print("Absorption dependencies import.")
        return 0
    if args.case_dir is None or args.mode is None:
        parser.error("case_dir and mode are required unless --check is set")
    script = ABSORPTION_DIR / "absorption.py"
    if not script.is_file():
        print(f"absorption.py not found at {script}. Set ABSORPTION_DIR to the DR16Q ABSORPTION directory.")
        return 1
    csv_path, norm_dir = resolve(args.case_dir, args.mode)
    print(f"absorption.py inputs: {csv_path.name} and {norm_dir}")
    spec_dir, temp = spectrum_dir(args.case_dir.resolve(), csv_path, norm_dir)
    try:
        completed = subprocess.run(
            [sys.executable, "absorption.py", str(csv_path), str(spec_dir)],
            cwd=ABSORPTION_DIR,
            check=False,
        )
    finally:
        if temp is not None:
            temp.cleanup()
    return completed.returncode

if __name__ == "__main__":
    raise SystemExit(main())