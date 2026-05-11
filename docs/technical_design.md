# Technical Design

## Technology Rationale
- Python + PySide6 were selected for rapid development of a desktop imaging workflow.
- VTK provides production-ready high-level primitives needed by this assignment:
  - vtkResliceImageViewer for MPR.
  - vtkSmartVolumeMapper for GPU/CPU volume rendering.
  - vtkDistanceWidget and vtkBorderWidget for measurement tools.
- pydicom + NumPy are used for robust metadata/pixel handling and fast ROI statistics.

## Data Loading Pipeline
The loader builds a 4D study model from real-world DICOM folders in these stages:
1. Recursively scan all files under the selected directory.
2. Read candidate DICOM objects with force-enabled parsing to tolerate extensionless clinical exports.
3. Keep only 2D pixel slices for the slice-based workflow.
4. Group slices by component using SeriesInstanceUID, SeriesDescription, and ImageType.
5. Group each component into temporal frames using a **spatial-temporal pivot**:
   - Spatially group slices by their projected position along the slice normal (`slice_pos`).
   - Temporally sort slices within each spatial group using `TemporalPositionIdentifier`, `TriggerTime`, acquisition number, and acquisition/content time.
   - Reconstruct the $i$-th 3D volume by gathering the $i$-th slice from every spatial location. This ensures robust 4D reconstruction even when acquisition timestamps (`TriggerTime`) jitter between slices in the same cardiac phase.
6. Expand simple single-file multi-frame pixel arrays into 2D frame candidates. When no per-frame position or temporal tag exists, frame index is used as a spatial fallback.
7. Build one `vtkImageData` volume per frame with computed dimensions, spacing, origin, float scalars, and a DICOM affine.
8. Apply the DICOM **Direction Matrix** (`ImageOrientationPatient`) directly to the `vtkImageData` when VTK supports it; otherwise, the same affine is kept as an actor-transform fallback.

This avoids common failures when datasets contain jittery temporal frames or non-axial acquisitions (e.g. Coronal/Sagittal), enabling accurate clinical browsing of 4D Flow datasets.

## Performance
- **Rendering**: Uses `vtkSmartVolumeMapper`, which selects the best available volume-rendering path for the local VTK/OpenGL environment.
- **Validation**: `check_dataset_compat.py` exercises the DICOM loader without launching the GUI and is the preferred way to verify a large external dataset before recording a demo.
- **Loading**: DICOM parsing and volume reconstruction run in a Qt worker thread so the application window can remain responsive while large clinical folders are scanned.

## Coordinate System and Synchronization
Voxel-to-world mapping uses the VTK 9 `vtkImageData` Direction Matrix support, which strictly implements the DICOM Affine transformation (Left-Posterior-Superior):

**DICOM geometry**:
- `ImageOrientationPatient` provides row and column direction cosines in LPS space.
- The slice normal is computed as `row x column`.
- `ImagePositionPatient` is projected onto this normal for physical slice sorting.
- DICOM `PixelSpacing = [row_spacing, column_spacing]` is mapped to VTK spacing as `(column_spacing, row_spacing, slice_spacing)`.
- Slice spacing is computed from adjacent projected positions when possible; `SpacingBetweenSlices` and `SliceThickness` are fallbacks.
- The affine is `world = origin + row * sx * i + column * sy * j + normal * sz * k`.

Synchronization behavior:
- The app keeps a shared active IJK index and converts it to LPS with the DICOM affine whenever the MPR cursor or 3D marker is updated.
- Interaction in any 2D view or the 3D view updates that shared index.
- ROI extraction projects the viewport rectangle back onto the active slice plane in DICOM affine space before converting to IJK voxel bounds.
- All views are synchronized through the same physical transform, ensuring consistent anatomical positioning across multi-planar reconstruction and volume rendering.

## 2D and 3D Feature Implementation
- MPR:
  - Axial, Coronal, Sagittal are mapped from the DICOM affine to the nearest patient axes (`FH`, `AP`, `RL`) instead of assuming raw array order.
  - View labels show the physical plane and slice-axis direction, e.g. `plane RL/AP | axis FH`.
  - Window/Level applied uniformly to all 2D viewers.
- Quantitative tools:
  - Distance measurement per MPR pane.
  - Rectangular ROI with NumPy statistics (voxel count, min, max, mean, std).
- Volume rendering:
  - vtkSmartVolumeMapper.
  - Transfer function presets: Soft Tissue, Bone, Vascular.
  - Trackball camera controls.

## 4D Viewing Implementation
- Component dropdown exposes mixed acquisitions such as magnitude and PCA/phase-like volumes.
- Frame slider exposes the temporal axis.
- Cine playback iterates through frames with a Qt timer.
- The same MPR, ROI, window/level, and 3D synchronization pipeline is reused for each active frame.

## Current Scope Boundary
- The implemented 4D workflow targets both folders containing per-slice DICOM files across time and multi-frame DICOM objects.
- Enhanced 4D Flow component identification (Magnitude, Velocity-RL, Velocity-AP, Velocity-FH) is supported via tag and description parsing.
- Future work could include automated vessel segmentation and flow quantification tools.
