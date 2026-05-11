from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mri_viewer.main import DicomLoader


def evaluate_folder(path: Path) -> tuple[bool, str]:
    try:
        study = DicomLoader.load_study(str(path))
        parts = []
        for component in study.component_names:
            frames = study.frames_by_component[component]
            first = frames[0]
            parts.append(
                f"component={component} frames={len(frames)} dims={first.dimensions} "
                f"spacing={first.spacing} origin={first.origin} vtk_direction={first.uses_vtk_direction}"
            )
        summary = "OK | " + " ; ".join(parts)
        return True, summary
    except Exception as exc:
        return False, f"FAIL | {exc}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate viewer compatibility with real DICOM folders.")
    parser.add_argument(
        "folders",
        nargs="*",
        default=["DATASET/AP/DICOM"],
        help="One or more folder paths to validate.",
    )
    args = parser.parse_args()

    all_ok = True
    for folder in args.folders:
        folder_path = (ROOT / folder).resolve() if not Path(folder).is_absolute() else Path(folder)
        if not folder_path.exists():
            print(f"[SKIP] {folder_path} | folder not found")
            all_ok = False
            continue

        ok, message = evaluate_folder(folder_path)
        state = "PASS" if ok else "FAIL"
        print(f"[{state}] {folder_path} | {message}")
        all_ok = all_ok and ok

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
