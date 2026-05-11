# LLM Usage Log

As per the assignment requirements, this log documents how LLM assistance was utilized, representative prompts, and crucially, how incorrect LLM outputs were identified and corrected.

## Representative Prompts Used

1. *"Write a Python script using PySide6 and VTK to create a 2x2 grid for MRI viewing: Axial, Coronal, Sagittal, and a 3D Volume."*
2. *"How do I parse a folder of DICOM files using pydicom and group them by ImageType and SeriesDescription into a 3D NumPy array?"*
3. *"Write a VTK pipeline to convert a 3D numpy array into vtkImageData, including passing PixelSpacing and SliceThickness."*
4. *"How do I use `vtkImageReslice` to extract an Axial plane from a 3D volume? Show me how to set the ResliceAxes."*
5. *"My PySide6 VTK app is crashing on Windows with a `'charmap' codec can't encode character` error when loading DICOM files. How do I fix this?"*
6. *"How do I sort DICOM slices temporally for a 4D Flow dataset? Which tags should I use?"*
7. *"Provide a Python snippet using VTK to add a rectangular ROI tool and calculate the mean and standard deviation of the voxels inside the ROI."*
8. *"How do I synchronize the current slice indices across three orthogonal VTK views when the user moves a QSlider?"*

---

## Cases of Incorrect LLM Code & Corrections

### 1. The MPR Reslice Geometry Bug (Ignoring DICOM Affine)
**What the LLM did:** When asked to extract Axial, Coronal, and Sagittal slices using `vtkImageReslice`, the LLM provided code that essentially assumed identity orientation (identity matrices with ad-hoc row/column swaps).
**How I identified it:** The `subject1` 4D Flow data was acquired in a coronal plane. The LLM's naive stacking caused the viewer to show the wrong anatomical planes (e.g., showing a Coronal image in the Axial viewport).
**How I corrected it:** I implemented native **Direction Matrix** support using the VTK 9.0+ `SetDirectionMatrix` API. This allows the `vtkImageData` to hold the absolute physical orientation of the scan, ensuring that the MPR viewers (configured to world-LPS alignment) and 3D volume rendering are always anatomically correct.

### 2. The 4D Temporal Sorting Bug (Naive TID Grouping)
**What the LLM did:** When asked to sort 4D datasets, the LLM grouped all slices by the `TemporalPositionIdentifier` (TID) tag.
**How I identified it:** I wrote a custom diagnostic script to inspect the `subject1` DICOM metadata and discovered that the Philips scanner used `TID = 1` for *all* files. Because of the LLM's naive grouping, 1650 files were dumped into a single corrupted volume. Furthermore, later attempts to group by `TriggerTime` failed due to minor acquisition jitter between slices.
**How I corrected it:** I implemented a robust **spatial-temporal pivot algorithm**. Instead of grouping by exact tags, I group all slices by their physical spatial location (`slice_pos`) first, sort them temporally at each location (using `TriggerTime` as a secondary key), and then reconstruct the volumes by gathering the $i$-th slice from every location. This keeps 3D frames spatially complete even when scanner timing metadata is imperfect.

### 3. The Windows Console Encoding Crash
**What the LLM did:** The LLM placed `print(dataset)` debug statements inside the DICOM loader loop to log the metadata parsing process.
**How I identified it:** Running the application on Windows caused a fatal `'charmap' codec can't encode character` crash. Real-world clinical DICOM data often contains Unicode/emoji characters in private tags or patient names, which Python's default Windows console encoding cannot handle.
**How I corrected it:** I removed the debug print statements from the inner loops and injected a sys-level workaround at the top of the application to force `sys.stdout` to use `utf-8` encoding with `errors='replace'`.

### 4. ROI Coordinate Space Conversion
**What the LLM did:** The LLM's initial implementation of the `vtkBorderWidget` mapped screen-space coordinates directly to IJK indices using an unscaled bounding box.
**How I identified it:** Testing the ROI tool yielded incorrect pixel values that didn't match the tissue under the box.
**How I corrected it:** I implemented a `vtkCoordinate` transformation pipeline to perform `display -> world -> IJK` conversion using the volume's affine matrix to ensure accurate statistical sampling.

### 5. Patient-Centric MPR vs Image-Centric Viewports
**What the LLM did:** Initial code aligned the "Axial", "Coronal", and "Sagittal" viewports with the raw dimensions of the image volume (X, Y, Z axes of the array).
**How I identified it:** If a scan was acquired in a Coronal orientation, the "Axial" viewport would show a Coronal slice, which is confusing for clinical use. The user feedback highlighted that the orientation (AP, RL, FH) was not properly reflected.
**How I corrected it:** I moved the geometry handling into the DICOM loader: slices are sorted by projected physical position, VTK direction matrices store the row/column/slice axes when available, and synchronization uses the same DICOM affine for IJK-to-LPS conversion. This prevents AP/RL/FH data from being interpreted as a raw axial Z stack.
