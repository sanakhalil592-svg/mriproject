import sys
print("Python version:", sys.version)
try:
    print("Importing numpy...")
    import numpy as np
    print("Numpy imported.")
    print("Importing pydicom...")
    import pydicom
    print("Pydicom imported.")
    print("Importing PySide6...")
    from PySide6 import QtWidgets
    print("PySide6 imported.")
    print("Importing VTK...")
    import vtk
    print("VTK imported.")
    print("Importing QVTK...")
    from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
    print("QVTK imported.")
    print("All basic deps imported.")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
