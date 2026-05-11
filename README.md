# MRI Viewer: 4D Flow & MPR + 3D Volume Rendering

This project implements a desktop MRI viewer for real DICOM data, including mixed magnitude/phase 4D Flow style folders, using Python, VTK, PySide6, pydicom, and NumPy.

## Why This Stack
- **Python**: Fast iteration for imaging workflows and research tools.
- **VTK**: Mature, production-ready high-level toolkit for MPR reslicing, volume rendering, measurement widgets, and spatial coordinate transformation.
- **PySide6**: Stable desktop UI framework with deep VTK integration (`QVTKRenderWindowInteractor`).
- **pydicom + NumPy**: Reliable metadata parsing (IOP, IPP, TriggerTime) and efficient voxel math for ROI statistics.

## Functional Coverage

### A. 2D Slice View
- [x] Load multi-component 4D DICOM series (e.g., Magnitude vs Phase Contrast / PCA).
- [x] MPR views (Axial, Sagittal, Coronal) backed by DICOM patient-space geometry.
- [x] Synchronized slice navigation across all MPR panes.
- [x] Window width / window level controls.
- [x] Distance measurement tool.
- [x] Rectangular ROI tool with voxel stats (min, max, mean, std).

### B. 3D View
- [x] 3D volume rendering through VTK smart volume mapping.
- [x] Camera controls (trackball rotate/pan/zoom).
- [x] Transfer function support (Soft Tissue, Bone, Vascular presets).
- [x] Synchronization with MPR views in physical Left-Posterior-Superior (LPS) space.

### C. Full 4D Flow Viewing
- [x] Temporal frame sorting using a spatial-temporal pivot: group by physical slice position, then order each location by temporal tags such as `TemporalPositionIdentifier` and `TriggerTime`.
- [x] Component mapping to separate phase contrast/PCA and magnitude-style components.
- [x] 4D frame slider for temporal navigation.
- [x] Cine playback loop.

## Handling Real-World DICOM Geometry
The loader handles common real-world clinical dataset variations:
- **Spatial Integrity**: slices are sorted by projecting `ImagePositionPatient` onto the normal derived from `ImageOrientationPatient`, not by filename, `InstanceNumber`, or raw Z alone.
- **Physical Spacing**: DICOM `PixelSpacing` is mapped correctly as row spacing to VTK Y and column spacing to VTK X; slice spacing is estimated from physical slice positions, with `SpacingBetweenSlices` / `SliceThickness` fallback.
- **Patient Space**: VTK 9 direction matrices are used when available so AP/RL/FH orientation is preserved in LPS patient coordinates.
- **Mixed Components**: component grouping uses `SeriesInstanceUID`, `SeriesDescription`, `ImageType`, and sequence metadata.

## Run

### 1. Install dependencies
```bash
py -3 -m pip install -r requirements.txt
```

### 2. Start the viewer
```bash
py -3 run.py
```

### 3. Load data
In the app, click **Load DICOM Folder** and select your dataset (for example, the extracted `subject1` DICOM folder).

For 4D Flow datasets, use:
- **Component dropdown** to switch between magnitude (`M_FFE` / `M_PCA`) and phase (`PHASE CONTRAST ... / P`) components.
- **4D Frame slider** to move through the cardiac cycle.
- **Play 4D** to start cine playback.

### 4. Validate a dataset headlessly
```bash
py -3 check_dataset_compat.py "D:/path/to/extracted/subject1"
```

The script prints component names, frame counts, volume dimensions, spacing, origin, and whether VTK native direction matrices are active. The external `subject1.zip` dataset is not committed to this repository.

Validated subject1 paths during development:
- `subject1/Dicom/AP/DICOM`: 3 separated components, 30 frames, 55 slices/frame, spacing about `1.875 x 1.875 x 2.7 mm`.
- `subject1/Dicom/RL_FH_AP/DICOM`: 2 separated components, 30 frames, 55 slices/frame, same physical spacing.

## Repository Layout
- `src/mri_viewer/main.py`: Main Viewer application, geometry engine, and DICOM loader.
- `run.py`: App entry point.
- `check_dataset_compat.py`: Headless compatibility validator.
- `docs/`: Technical notes, LLM Usage Log, and Scope Note.
