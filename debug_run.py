import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

try:
    print("Attempting to import MainWindow...")
    from mri_viewer.main import MainWindow
    print("Import successful!")
    from PySide6 import QtWidgets
    app = QtWidgets.QApplication(sys.argv)
    print("QApplication created.")
    window = MainWindow()
    print("MainWindow created.")
    # window.show()
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
