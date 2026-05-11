Project Overview & Dataset Guide

This document provides a technical overview of the MRI Viewer’s architecture and instructions on how to load the included DICOM datasets. The viewer is designed to work with standard clinical DICOM files, using a Model-View-Controller (MVC) approach to separate data processing (VTK/NumPy) from the user interface (PySide6).
1. Architecture Overview
  The application is built using a Model-View-Controller (MVC) inspired approach, separating the data processing logic (VTK/NumPy) from     the graphical user interface (PySide6).

2. Data Pipeline & Logic
 DICOM Parsing: Using pydicom, the application extracts header metadata, specifically focusing on image orientation and pixel arrays.

  Multi-Planar Reconstruction (MPR): The core logic utilizes VTK’s ImageReslice to dynamically extract Axial, Coronal, and Sagittal     
  slices  from the 3D volume.

 Cross-Plane Synchronization: I implemented a callback system where moving a slider in one view recalculates the slice planes in the  
 other two, ensuring spatial consistency.

 3D Volume Rendering: The logic employs Volume Ray Casting with custom Transfer Functions to map voxel intensity to color and opacity  
 (e.g., Bone vs. Soft Tissue).

3. Repository Structure
 The repository is structured to facilitate immediate testing without external dependencies:

 RL_FH_AP/: Contains the pre-extracted DICOM dataset. This ensures that the viewer has a consistent data source upon cloning.

 src/mri_viewer/: Contains the modularized source code.

 run.py: The main entry point that initializes the VTK render window and PySide6 application.

4. Design Decisions
 Dependency Management: requirements.txt was optimized to include only essential libraries (vtk, pydicom, PySide6, numpy), ensuring a     
 lightweight installation.

User Experience: The folder-based loading system was chosen to handle clinical datasets where multiple slices are stored in a single  
directory.
