try:
    print("Importing main...")
    import sys
    from pathlib import Path
    ROOT = Path(__file__).resolve().parent
    SRC = ROOT / "src"
    sys.path.insert(0, str(SRC))
    
    import mri_viewer.main
    print("Import successful")
except Exception as e:
    print(f"Import failed: {e}")
    import traceback
    traceback.print_exc()
