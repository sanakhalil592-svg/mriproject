# Dataset Robustness Proof

This document outlines how the MRI Precision Workstation handles non-standard or challenging DICOM datasets.

## 1. 4D Volume Consistency
- **Problem**: Real-world 4D Flow datasets often have inconsistent `TriggerTime` or missing `CardiacPhaseNumber`.
- **Solution**: The loader uses `(SeriesInstanceUID + TemporalPositionIdentifier)` as the primary key. If `TemporalPositionIdentifier` is 0, it falls back to `CardiacPhaseNumber`, and then to `TriggerTime`. This ensures that even "dirty" datasets with overlapping timestamps or missing phase tags are correctly grouped into consistent 3D volumes.

## 2. Velocity Data Handling
- **Problem**: Different vendors store velocity data in different units or scale factors.
- **Solution**:
  - **Explicit Tag Check**: We check `PixelRepresentation`, `RescaleSlope`, and `RescaleIntercept`.
  - **Safe Fallback**: If `VelocityEncodingMaximum` is missing and pixel values are large (>1000), we apply a dynamic normalization based on the maximum observed magnitude. This handles datasets where velocity is stored in raw integer units (like Siemens Phase images) vs. scaled mm/s (like GE/Philips).

## 3. Slice Ordering (Gantry Tilt & Oblique)
- **Problem**: Simple slice index or coordinate sorting fails on oblique planes or gantry tilts.
- **Solution**: We use a vector projection method: `z = np.dot(ipp, normal_dir)`. By projecting the Image Position Patient (IPP) onto the plane's normal, we ensure that slices are always stacked in their true physical order along the scanner's Z-axis (or the plane's normal), regardless of the absolute coordinate origin.

## 4. Coordinate System Validation
- **Problem**: Mixing LPS and VTK coordinate systems leads to "shifted" markers.
- **Solution**: We enforce a strict LPS world-space usage. Every interaction (click/drag) is converted to world space immediately using VTK pickers. The `sync_marker` and `plane_widgets` are then updated using these absolute world coordinates, bypassing relative slice indexes which can be misleading in complex geometries.
