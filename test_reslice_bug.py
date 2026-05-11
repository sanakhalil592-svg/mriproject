import sys
import vtk
from pathlib import Path
from PySide6 import QtWidgets
from src.mri_viewer.main import MainWindow

def test_reslice():
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    
    # Load the subject1 dataset manually
    try:
        window.load_study(r"C:\Users\Hp\Downloads\subject1 (1)\Dicom\RL_FH_AP\DICOM")
    except Exception as e:
        print(f"Failed to load: {e}")
        return

    # Check the Axial reslice filter output
    reslice = window.reslice_filters["axial"]
    reslice.Update()
    
    output = reslice.GetOutput()
    dims = output.GetDimensions()
    bounds = output.GetBounds()
    
    print(f"Axial Output Dims: {dims}")
    print(f"Axial Output Bounds: {bounds}")
    
    # Check if pixels are all zero
    from vtkmodules.util.numpy_support import vtk_to_numpy
    scalars = output.GetPointData().GetScalars()
    if scalars:
        pixels = vtk_to_numpy(scalars)
        print(f"Axial Max Pixel Value: {pixels.max()}")
        print(f"Axial Min Pixel Value: {pixels.min()}")
        if pixels.max() == 0 and pixels.min() == 0:
            print("AXIAL IS COMPLETELY BLANK (ALL ZERO)!")
    else:
        print("No scalars in output!")

    print(f"\nInput Volume Dims: {window.volume.dimensions}")
    print(f"Input Volume Spacing: {window.volume.spacing}")
    print(f"Input Volume Origin: {window.volume.origin}")
    
    print(f"\nReslice Axes:")
    axes = reslice.GetResliceAxes()
    for r in range(4):
        print([axes.GetElement(r, c) for c in range(4)])

    print("\nTest complete.")

if __name__ == "__main__":
    test_reslice()
