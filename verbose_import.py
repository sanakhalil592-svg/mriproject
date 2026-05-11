import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

print("Importing mri_viewer.main...")
try:
    import mri_viewer.main
    print("mri_viewer.main imported successfully.")
except Exception as e:
    print(f"FAILED TO IMPORT: {e}")
    import traceback
    traceback.print_exc()
