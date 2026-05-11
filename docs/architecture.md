# MRI Precision Workstation — Architecture & Design

## 1. Multi-Planar Reconstruction (MPR) Synchronization
The MPR system is built on a unified LPS (Left-Posterior-Superior) world-space coordinate system. 

### Synchronization Logic:
- **Unified Cursor**: `current_world` (3D LPS coordinate) is the source of truth.
- **Reslice Matrices**: For each view (Axial, Coronal, Sagittal), a 4x4 `vtkMatrix4x4` is constructed.
  - Column 0: View X-axis in LPS.
  - Column 1: View Y-axis in LPS.
  - Column 2: View Normal in LPS.
  - Column 3: The `current_world` position (LPS).
- **Image Reslicing**: `vtkImageReslice` uses these matrices to extract 2D slices from the 3D volume.
- **Plane Widgets**: Interactive 3D planes are updated by shifting their origin and points along their normals to always pass through `current_world`.

## 2. 4D Flow Data Handling
### Frame Grouping
Datasets are indexed using `(SeriesInstanceUID + TemporalPositionIdentifier)` as the primary grouping key. This ensures that multi-frame DICOMs and multi-series acquisitions are correctly associated even when `TriggerTime` or `CardiacPhaseNumber` are missing or inconsistent.

### Velocity/Phase Normalization
Phase data is automatically detected and normalized. If raw pixel values exceed 1000 (standard for non-scaled velocity data), they are scaled to a [-1, 1] range relative to the maximum observed value, ensuring consistent visualization regardless of the vendor's scaling method (`RescaleSlope`/`Intercept` or `VelocityEncodingMaximum`).

## 3. Rendering Pipeline
- **GPU Acceleration**: `vtkGPUVolumeRayCastMapper` is used for high-performance volumetric rendering.
- **Throttling**: Rendering is managed via `_request_render` to prevent UI event loop flooding. A single render call is made at the end of the synchronization cycle.
- **Coordinate Consistency**: `vtkImageData` is initialized with a `DirectionMatrix` derived from the DICOM `ImageOrientationPatient`, ensuring that VTK world coordinates map exactly to physical patient coordinates (LPS).

## 4. Measurement Tools
- **Distance**: Calculated as `np.linalg.norm(p2 - p1)` between two points in LPS world space, ensuring anatomically correct measurements regardless of slice orientation or gantry tilt.
- **ROI Analysis**: Statistics (min, max, mean, std) are computed in voxel space by transforming world coordinates back to IJK indexes.
