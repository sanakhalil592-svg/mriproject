import sys
from PySide6 import QtWidgets
import vtk
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

def test():
    app = QtWidgets.QApplication(sys.argv)
    window = QtWidgets.QMainWindow()
    widget = QVTKRenderWindowInteractor(window)
    window.setCentralWidget(widget)
    window.show()
    print("Test successful")
    # sys.exit(app.exec()) # Don't block
    return 0

if __name__ == "__main__":
    try:
        test()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
