from __future__ import annotations
import logging
logging.basicConfig(level=logging.INFO)
logging.info("File loading...")
import sys
import subprocess
import threading
from itertools import permutations
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pydicom
from PySide6 import QtCore, QtWidgets, QtGui
from PySide6.QtCore import Signal
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
# Suppress VTK debug/warning spam in clinical mode
vtk.vtkObject.GlobalWarningDisplayOff()
# Safest cross-platform alias — with fallback for older VTK builds


def safe_call(fn, default=None):
    """Generic try/except wrapper for fragile VTK calls."""
    try:
        return fn()
    except Exception:
        return default


def safe_vtk_to_numpy(scalars):
    """Null-safe wrapper for vtk_to_numpy. Returns None if array is empty/None."""
    if scalars is None:
        return None
    arr = vtk_to_numpy(scalars)
    if arr is None or len(arr) == 0:
        return None
    return arr


def set_vtk_input(obj, data):
    """Safe VTK input setter with explicit support for mappers and filters."""
    if obj is None:
        return
    try:
        if hasattr(obj, "SetInputData"):
            obj.SetInputData(data)
        elif hasattr(obj, "SetInputConnection") and data is not None:
            if hasattr(data, "GetProducerPort"):
                obj.SetInputConnection(data.GetProducerPort())
            elif hasattr(data, "GetOutputPort"):
                obj.SetInputConnection(data.GetOutputPort())
    except Exception:
        pass


# Fallback for older VTK builds that lack vtkSmartVolumeMapper in the module
try:
    _smart_mapper_cls = vtkSmartVolumeMapper
except NameError:
    try:
        _smart_mapper_cls = vtk.vtkSmartVolumeMapper
    except AttributeError:
        _smart_mapper_cls = vtk.vtkFixedPointVolumeRayCastMapper
vtkSmartVolumeMapper = _smart_mapper_cls


@dataclass
class DicomVolume:
    image_data: vtk.vtkImageData
    spacing: Tuple[float, float, float]
    origin: Tuple[float, float, float]
    dimensions: Tuple[int, int, int]
    series_uid: str
    component_label: str
    component_role: str
    velocity_axis: str | None
    frame_label: str
    frame_index: int
    frame_count: int
    affine_matrix: vtk.vtkMatrix4x4
    uses_vtk_direction: bool = False
    vector_data: vtk.vtkFloatArray | None = None


@dataclass
class AppState:
    volume: DicomVolume | None = None
    frames: List[DicomVolume] = field(default_factory=list)
    frame_index: int = 0
    component: str | None = None
    ijk: List[int] = field(default_factory=lambda: [0, 0, 0])
    ijk_f: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    window: float = 1000.0
    level: float = 0.0


class VolumeManager:
    def __init__(self, state: AppState, mw: Any):
        self.state = state
        self.mw = mw

    def set_volume(self, volume: DicomVolume, frame_index: int = 0):
        if volume is None:
            return

        with QtCore.QMutexLocker(self.mw.vtk_lock):
            self.state.volume = volume
            self.state.frame_index = frame_index

        self.mw.configure_mpr_orientation_from_volume(volume)
            
        self.mw.update_pipeline(reason="frame_changed" if frame_index > 0 else "volume_changed")

    def set_frame(self, index: int):
        with QtCore.QMutexLocker(self.mw.vtk_lock):
            frames = self.state.frames
            if not frames:
                return

            index = max(0, min(index, len(frames) - 1))
            volume = frames[index]

        self.set_volume(volume, index)

    def advance_frame(self) -> None:
        with QtCore.QMutexLocker(self.mw.vtk_lock):
            if not self.mw.study or not self.state.component:
                return
            frames = self.mw.study.frames_by_component[self.state.component]
        if len(frames) < 2:
            return
            
        if self.mw.is_flow_mode and self.state.volume:
            v_vol = self.state.volume
            if v_vol is None or not self.mw.ensure_velocity_vectors_for_current_frame():
                return

            dims = v_vol.dimensions
            i, j, k = self.state.ijk
            dt = 1.0 # normalize velocity to physical spacing if needed
            
            # 4D Flow Vector tracking logic
            try:
                pd = v_vol.image_data.GetPointData()
                vectors = pd.GetArray("VelocityVectors")
                
                comp = v_vol.component_label
                flow_vx, flow_vy, flow_vz = 0.0, 0.0, 0.0

                if vectors:
                    idx = k * (dims[1] * dims[0]) + j * dims[0] + i
                    num = vectors.GetNumberOfTuples()
                    if 0 <= idx < num:
                        vec = vectors.GetTuple(idx)
                        # Map back to expected components if relying on 'comp'
                        if comp == "Velocity" or comp == "RL": flow_vx = vec[0] * dt
                        if comp == "Velocity" or comp == "AP": flow_vy = vec[1] * dt
                        if comp == "Velocity" or comp == "FH": flow_vz = vec[2] * dt
                    else:
                        # Safety fallback: if out of bounds, stop displacement
                        return
                else:
                    v = v_vol.image_data.GetScalarComponentAsDouble(i, j, k, 0)
                    displacement_mm = v * dt
                    if comp == "RL": flow_vx = displacement_mm
                    elif comp == "AP": flow_vy = displacement_mm
                    elif comp == "FH": flow_vz = displacement_mm
                
                # Physical to Voxel coordinate transformation
                if abs(flow_vx) > 1e-5 or abs(flow_vy) > 1e-5 or abs(flow_vz) > 1e-5:
                    inv = vtk.vtkMatrix4x4()
                    inv.DeepCopy(v_vol.affine_matrix)
                    if abs(inv.Determinant()) > 1e-8:
                        try:
                            inv.Invert()
                        except Exception:
                            import logging
                            logging.warning("Flow marker failed: affine singular")
                            return
                        
                        # Transform purely as a vector (ignore translation)
                        disp_ijk = [0.0, 0.0, 0.0]
                        for r in range(3):
                            disp_ijk[r] = (inv.GetElement(r, 0) * flow_vx +
                                           inv.GetElement(r, 1) * flow_vy +
                                           inv.GetElement(r, 2) * flow_vz)
                        
                        self.state.ijk_f[0] += disp_ijk[0]
                        self.state.ijk_f[1] += disp_ijk[1]
                        self.state.ijk_f[2] += disp_ijk[2]

                        new_ijk = [
                            int(round(self.state.ijk_f[0])),
                            int(round(self.state.ijk_f[1])),
                            int(round(self.state.ijk_f[2]))
                        ]
                        
                        # Boundary clamping
                        dims = self.state.volume.dimensions
                        new_ijk[0] = max(0, min(new_ijk[0], dims[0]-1))
                        new_ijk[1] = max(0, min(new_ijk[1], dims[1]-1))
                        new_ijk[2] = max(0, min(new_ijk[2], dims[2]-1))
                        
                        self.mw.set_state_ijk(new_ijk)
            except Exception:
                pass

        frames = self.state.frames
        if not frames:
            return
        next_index = (self.state.frame_index + 1) % len(frames)
        self.set_frame(next_index)


class MPRManager:
    def __init__(self, state: AppState, viewers: Dict[str, vtk.vtkResliceImageViewer], mw: Any):
        self.state = state
        self.viewers = viewers
        self.mw = mw
        self.reslice_filters = {}

    def update_mpr(self, img):
        if img is None:
            return

        dims = img.GetDimensions()
        center_ijk = [dims[0] / 2.0, dims[1] / 2.0, dims[2] / 2.0]
        if self.state.volume is not None and self.state.volume.affine_matrix is not None:
            center = self.mw.safe_multiply_point(self.state.volume.affine_matrix, tuple(center_ijk))
        else:
            center = center_ijk

        for key, viewer in self.viewers.items():
            viewer.SetInputData(img)
            axis = self.mw.orientation_axis.get(key, 2)
            viewer.SetSlice(max(0, min(dims[axis] - 1, int(round(center_ijk[axis])))))
            cursor = viewer.GetResliceCursor()
            if cursor:
                cursor.SetCenter(center)
                cursor.Update()

    def initialize_viewers(self, reset_camera: bool = False) -> None:
        if self.state.volume is None:
            return

        if self.state.volume.image_data is None:
            return
        # Guard: skip if VTK volume has no geometry yet
        if self.state.volume.image_data.GetPointData().GetScalars() is None:
            return
            
        dims = self.state.volume.dimensions
        scalar_range = self.state.volume.image_data.GetScalarRange()
        if scalar_range is None:
            return

        s_min, s_max = scalar_range
        if abs(s_max - s_min) < 1e-8:
            return
            
        data_min, data_max = scalar_range

        window = data_max - data_min
        level = (data_max + data_min) / 2

        if not self.mw.play_timer.isActive():
            self.mw.window_slider.blockSignals(True)
            self.mw.level_slider.blockSignals(True)
            self.mw.window_slider.setRange(1, max(8000, int(window * 3)))
            self.mw.window_slider.setValue(int(window))
            self.mw.level_slider.setRange(int(data_min - window), int(data_max + window))
            self.mw.level_slider.setValue(int(level))
            self.mw.window_slider.blockSignals(False)
            self.mw.level_slider.blockSignals(False)

            for key, slider in self.mw.slice_sliders.items():
                if slider:
                    axis = self.mw.orientation_axis[key]
                    slider.blockSignals(True)
                    slider.setRange(0, dims[axis] - 1)
                    slider.setValue(self.state.ijk[axis])
                    slider.setEnabled(True)
                    slider.blockSignals(False)

        for key, viewer in self.viewers.items():
            cursor_widget = viewer.GetResliceCursorWidget()
            if cursor_widget:
                # Set input data directly to the viewer (standard VTK MPR approach)
                viewer.SetInputData(self.state.volume.image_data)
                cursor_widget.On()
            
            # 2. Update World-Space Center & Orientation (STRICT SAFE MODE)
            if not self.mw.has_affine():
                return
            world_center = self.mw.safe_multiply_point(self.state.volume.affine_matrix, tuple(self.state.ijk))
            
            reslice_cursor = viewer.GetResliceCursor()
            if reslice_cursor:
                reslice_cursor.SetCenter(world_center)
                reslice_cursor.Update()
            
            if not self.mw.play_timer.isActive():
                viewer.SetColorWindow(float(window))
                viewer.SetColorLevel(float(level))
            
            if reset_camera:
                renderer = viewer.GetRenderer()
                camera = renderer.GetActiveCamera()
                camera.ParallelProjectionOn()

                # --- Derive camera direction from the actual affine matrix ---
                # This correctly handles oblique/cardiac data whose voxel axes
                # don't align with world (LPS) axes.
                #
                # orientation_axis[key] = the voxel axis index used as slice normal.
                # The world-space direction of that voxel axis = column N of the affine.
                affine = self.state.volume.affine_matrix
                normal_voxel_axis = self.mw.orientation_axis.get(key, 2)

                cam_dir = np.array([
                    affine.GetElement(0, normal_voxel_axis),
                    affine.GetElement(1, normal_voxel_axis),
                    affine.GetElement(2, normal_voxel_axis),
                ], dtype=np.float64)
                cam_norm = np.linalg.norm(cam_dir)
                if cam_norm > 1e-8:
                    cam_dir = cam_dir / cam_norm
                else:
                    fallback = {"axial": [0,0,1], "coronal": [0,-1,0], "sagittal": [1,0,0]}
                    cam_dir = np.array(fallback.get(key, [0,0,1]), dtype=np.float64)

                # --- Derive ViewUp from the affine matrix ---
                # Coronal / Sagittal: "up" = FH (superior) direction
                #   = world direction of the voxel axis used as axial slice normal
                # Axial: "up" = -(AP direction) [DICOM: anterior at bottom]
                #   = world direction of the voxel axis used as coronal slice normal, negated
                if key == "axial":
                    ap_axis = self.mw.orientation_axis.get("coronal", 1)
                    view_up = np.array([
                        affine.GetElement(0, ap_axis),
                        affine.GetElement(1, ap_axis),
                        affine.GetElement(2, ap_axis),
                    ], dtype=np.float64)
                    view_up = -view_up  # DICOM: anterior at bottom → negate AP
                else:
                    fh_axis = self.mw.orientation_axis.get("axial", 2)
                    view_up = np.array([
                        affine.GetElement(0, fh_axis),
                        affine.GetElement(1, fh_axis),
                        affine.GetElement(2, fh_axis),
                    ], dtype=np.float64)
                    # Ensure it points toward head (not feet): world-Z component >= 0
                    if view_up[2] < 0:
                        view_up = -view_up

                # Gram-Schmidt: orthogonalize view_up against cam_dir
                view_up = view_up - np.dot(view_up, cam_dir) * cam_dir
                up_norm = np.linalg.norm(view_up)
                if up_norm > 1e-8:
                    view_up = view_up / up_norm
                else:
                    view_up = np.array([0.0, 0.0, 1.0])

                # Set camera BEFORE ResetCamera so VTK fits along the correct axis
                initial_dist = 500.0
                camera.SetFocalPoint(world_center[0], world_center[1], world_center[2])
                camera.SetPosition(
                    world_center[0] + cam_dir[0] * initial_dist,
                    world_center[1] + cam_dir[1] * initial_dist,
                    world_center[2] + cam_dir[2] * initial_dist,
                )
                camera.SetViewUp(view_up[0], view_up[1], view_up[2])

                # ResetCamera now knows the correct view direction → fits properly
                renderer.ResetCamera()

                # Re-center on world_center (ResetCamera may shift focal point slightly)
                distance = camera.GetDistance()
                camera.SetFocalPoint(world_center[0], world_center[1], world_center[2])
                camera.SetPosition(
                    world_center[0] + cam_dir[0] * distance,
                    world_center[1] + cam_dir[1] * distance,
                    world_center[2] + cam_dir[2] * distance,
                )
                camera.SetViewUp(view_up[0], view_up[1], view_up[2])

                camera.Zoom(1.8)
                renderer.ResetCameraClippingRange()
            
        self.mw._dirty["render"] = True
        self.mw.request_render()

        self.mw.update_sync_marker()

        if reset_camera or self.mw._dirty.get("volume_render", False):
            self.mw.configure_volume_rendering(reset_camera=reset_camera)
            self.mw._dirty["volume_render"] = False

        for viewer in self.viewers.values():
            viewer.GetRenderer().ResetCameraClippingRange()


class FlowManager:
    def __init__(self, state: AppState, mw: Any):
        self.state = state
        self.mw = mw

    def toggle_4d_flow(self, checked: bool) -> None:
        self.mw.is_flow_mode = checked
        if checked:
            if self.mw.ensure_velocity_vectors_for_current_frame():
                self.mw.status_label.setText("4D Flow Analysis Enabled: synchronization marker will follow velocity vectors.")
            else:
                self.mw.status_label.setText("4D Flow Analysis Enabled: RL/AP/FH phase vectors are not available for this loaded component set.")
        else:
            self.mw.status_label.setText("4D Flow Analysis Disabled.")
        if self.state.volume is not None:
            self.mw.configure_volume_rendering()
            self.mw.request_render()

    def update_sync_marker(self) -> None:
        if self.state.volume is None:
            return

        if not self.mw.has_affine():
            return

        world_pos = self.mw.safe_multiply_point(self.state.volume.affine_matrix, tuple(self.state.ijk))
        self.mw.marker_actor.SetPosition(world_pos)
        
        for key, viewer in self.mw.mpr_viewers.items():
            cursor_widget = viewer.GetResliceCursorWidget()
            if cursor_widget:
                cursor_widget.Render()


class ROIManager:
    def __init__(self, state: AppState, mw: Any):
        self.state = state
        self.mw = mw

    def toggle_roi_tools(self, state: int) -> None:
        if self.state.volume is None or self.state.volume.image_data is None:
            return
        enabled = (state == QtCore.Qt.CheckState.Checked)
        for widget in self.mw.roi_widgets.values():
            if enabled: widget.On()
            else: widget.Off()

    def toggle_distance_tools(self, state: int) -> None:
        if self.state.volume is None or self.state.volume.image_data is None:
            return
        enabled = (state == QtCore.Qt.CheckState.Checked)
        for widget in self.mw.distance_widgets.values():
            if enabled: widget.On()
            else: widget.Off()

    def on_roi_finished(self, key: str) -> None:
        if self.state.volume is None or self.state.volume.image_data is None or self.mw.roi_analyzer is None:
            return
            
        render_window = self.mw.vtk_widgets[key].GetRenderWindow()
        if not render_window:
            return
            
        renderer = render_window.GetRenderers().GetFirstRenderer()
        if not renderer:
            return
            
        representation = self.mw.roi_widgets[key].GetRepresentation()
        pos1 = representation.GetPosition()
        pos2 = representation.GetPosition2()
        
        # FIX 5: Prevent out-of-bounds ROI extraction from widget state errors
        if not (0 <= pos1[0] <= 1 and 0 <= pos1[1] <= 1):
            return
        
        # Calculate viewport coordinates
        size = render_window.GetSize()
        x1, y1 = int(pos1[0] * size[0]), int(pos1[1] * size[1])
        x2, y2 = int((pos1[0] + pos2[0]) * size[0]), int((pos1[1] + pos2[1]) * size[1])
        
        # Ensure x1 < x2 and y1 < y2
        x_min, x_max = min(x1, x2), max(x1, x2)
        y_min, y_max = min(y1, y2), max(y1, y2)
        
        axis = self.mw.orientation_axis[key]
        slice_index = self.state.ijk[axis]
        stats = self.mw.roi_analyzer.analyze_viewport_roi(
            renderer,
            (x_min, y_min, x_max, y_max),
            axis,
            slice_index,
        )
        
        if stats:
            msg = (f"ROI {key.upper()}: Mean={stats['mean']:.1f}, "
                   f"Std={stats['std']:.1f}, Max={stats['max']:.1f}, "
                   f"Area={stats['count']}px")
            self.mw.status_label.setText(msg)


@dataclass
class StudyData:
    component_names: List[str]
    frames_by_component: Dict[str, List[DicomVolume]]
    default_component: str


class DicomLoader:
    @staticmethod
    def _safe_float(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _safe_int(value: Any, default: int = 0) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _should_skip_path(file_path: Path, root: Path) -> bool:
        if file_path.suffix.lower() in {".mat", ".py", ".pyc", ".txt", ".log", ".md", ".json", ".toml", ".cfg", ".ini"}:
            return True
        skip_dirs = {
            ".git",
            ".hg",
            ".svn",
            ".venv",
            "venv",
            "env",
            "__pycache__",
            "site-packages",
            "dist-info",
        }
        try:
            rel_parts = file_path.relative_to(root).parts[:-1]
        except ValueError:
            rel_parts = file_path.parts[:-1]
        return any(part in skip_dirs or part.startswith(".") for part in rel_parts)

    @staticmethod
    def _to_float_list(value: Any, length: int, default: List[float]) -> List[float]:
        if value is None:
            return list(default)
        try:
            values = list(value)
        except TypeError:
            return list(default)
        if len(values) < length:
            return list(default)
        return [DicomLoader._safe_float(v, default[i]) for i, v in enumerate(values[:length])]

    @staticmethod
    def _functional_group_value(
        ds: pydicom.dataset.Dataset,
        frame_index: int | None,
        sequence_name: str,
        attribute_name: str,
    ) -> Any:
        if frame_index is not None:
            per_frame = getattr(ds, "PerFrameFunctionalGroupsSequence", None)
            if per_frame is not None and frame_index < len(per_frame):
                seq = getattr(per_frame[frame_index], sequence_name, None)
                if seq is not None and len(seq) > 0:
                    value = getattr(seq[0], attribute_name, None)
                    if value is not None:
                        return value

        direct = getattr(ds, attribute_name, None)
        if direct is not None:
            return direct

        shared = getattr(ds, "SharedFunctionalGroupsSequence", None)
        if shared is not None and len(shared) > 0:
            seq = getattr(shared[0], sequence_name, None)
            if seq is not None and len(seq) > 0:
                value = getattr(seq[0], attribute_name, None)
                if value is not None:
                    return value

        return None

    @staticmethod
    def _image_orientation(ds: pydicom.dataset.Dataset, frame_index: int | None = None) -> List[float]:
        value = DicomLoader._functional_group_value(
            ds, frame_index, "PlaneOrientationSequence", "ImageOrientationPatient"
        )
        return DicomLoader._to_float_list(value, 6, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])

    @staticmethod
    def _image_position(ds: pydicom.dataset.Dataset, frame_index: int | None = None) -> List[float]:
        value = DicomLoader._functional_group_value(
            ds, frame_index, "PlanePositionSequence", "ImagePositionPatient"
        )
        return DicomLoader._to_float_list(value, 3, [0.0, 0.0, 0.0])

    @staticmethod
    def _pixel_spacing(ds: pydicom.dataset.Dataset, frame_index: int | None = None) -> List[float]:
        value = DicomLoader._functional_group_value(
            ds, frame_index, "PixelMeasuresSequence", "PixelSpacing"
        )
        return DicomLoader._to_float_list(value, 2, [1.0, 1.0])

    @staticmethod
    def _slice_spacing_value(ds: pydicom.dataset.Dataset, frame_index: int | None = None) -> float:
        value = DicomLoader._functional_group_value(
            ds, frame_index, "PixelMeasuresSequence", "SpacingBetweenSlices"
        )
        if value is None:
            value = DicomLoader._functional_group_value(
                ds, frame_index, "PixelMeasuresSequence", "SliceThickness"
            )
        return DicomLoader._safe_float(value, 1.0)

    @staticmethod
    def _per_frame_sequence_value(
        ds: pydicom.dataset.Dataset,
        frame_index: int | None,
        sequence_name: str,
        attribute_names: Tuple[str, ...],
    ) -> Any:
        if frame_index is None:
            return None
        per_frame = getattr(ds, "PerFrameFunctionalGroupsSequence", None)
        if per_frame is None or frame_index >= len(per_frame):
            return None
        seq = getattr(per_frame[frame_index], sequence_name, None)
        if seq is None or len(seq) == 0:
            return None
        item = seq[0]
        for attr in attribute_names:
            value = getattr(item, attr, None)
            if value is not None:
                return value
        return None

    @staticmethod
    def _temporal_position_value(ds: pydicom.dataset.Dataset, frame_index: int = 0) -> Any:
        direct = getattr(ds, "TemporalPositionIdentifier", None)
        if direct is not None:
            return direct
        value = DicomLoader._per_frame_sequence_value(
            ds,
            frame_index,
            "FrameContentSequence",
            ("TemporalPositionIdentifier", "TemporalPositionIndex", "DimensionIndexValues"),
        )
        return value

    @staticmethod
    def _temporal_sort_tuple(value: Any, fallback: int) -> Tuple[int, ...]:
        if value is None:
            return (fallback,)
        if isinstance(value, (str, bytes)):
            return (DicomLoader._safe_int(value, fallback),)
        try:
            values = list(value)
        except TypeError:
            return (DicomLoader._safe_int(value, fallback),)
        if not values:
            return (fallback,)
        return tuple(DicomLoader._safe_int(v, fallback) for v in values)

    @staticmethod
    def _trigger_time_value(ds: pydicom.dataset.Dataset, frame_index: int = 0) -> float:
        direct = getattr(ds, "TriggerTime", None)
        if direct is not None:
            return DicomLoader._safe_float(direct, float("inf"))
        value = DicomLoader._per_frame_sequence_value(
            ds,
            frame_index,
            "FrameContentSequence",
            ("TriggerTime", "FrameReferenceTime"),
        )
        return DicomLoader._safe_float(value, float("inf"))

    @staticmethod
    def _compute_slice_position(ds: pydicom.dataset.Dataset, fallback: int, frame_index: int | None = None) -> float:
        raw_position = DicomLoader._functional_group_value(
            ds, frame_index, "PlanePositionSequence", "ImagePositionPatient"
        )
        if raw_position is not None:
            position = DicomLoader._to_float_list(raw_position, 3, [0.0, 0.0, 0.0])
            orientation = DicomLoader._image_orientation(ds, frame_index)
            row = np.array(orientation[:3], dtype=np.float64)
            col = np.array(orientation[3:6], dtype=np.float64)
            normal = np.cross(row, col)
            norm = float(np.linalg.norm(normal))
            if norm > 1e-8:
                normal = normal / norm
                point = np.array(position[:3], dtype=np.float64)
                return float(np.dot(point, normal))

        slice_location = getattr(ds, "SliceLocation", None)
        if slice_location is not None:
            return DicomLoader._safe_float(slice_location, float(fallback))

        frame_count = DicomLoader._safe_int(getattr(ds, "NumberOfFrames", 0), 0)
        has_temporal_tag = (
            getattr(ds, "TemporalPositionIdentifier", None) is not None
            or getattr(ds, "TriggerTime", None) is not None
        )
        if frame_count > 1 and frame_index is not None and not has_temporal_tag:
            return float(frame_index)

        return float(fallback)

    @staticmethod
    def _frame_key(ds: pydicom.dataset.Dataset, frame_index: int = 0) -> Tuple[Any, ...]:
        trigger = DicomLoader._trigger_time_value(ds, frame_index)
        return (
            DicomLoader._temporal_position_value(ds, frame_index),
            -1.0 if trigger == float("inf") else trigger,
            DicomLoader._safe_int(getattr(ds, "AcquisitionNumber", None), -1),
            str(getattr(ds, "ContentTime", "")),
        )

    @staticmethod
    def _temporal_sort_key(ds: pydicom.dataset.Dataset, frame_index: int, file_index: int) -> Tuple[Any, ...]:
        tid_value = DicomLoader._temporal_sort_tuple(
            DicomLoader._temporal_position_value(ds, frame_index),
            frame_index,
        )
        trigger = DicomLoader._trigger_time_value(ds, frame_index)
        acquisition = DicomLoader._safe_int(getattr(ds, "AcquisitionNumber", None), -1)
        acquisition_time = str(getattr(ds, "AcquisitionTime", ""))
        content_time = str(getattr(ds, "ContentTime", ""))
        return (tid_value, trigger, acquisition, acquisition_time, content_time, frame_index, file_index)

    @staticmethod
    def _frame_label(key: Tuple[Any, ...], index: int, total: int) -> str:
        tid, trigger_time, acquisition_number, content_time = key
        trigger_text = "-" if trigger_time == -1.0 else f"{trigger_time:.1f} ms"
        tid_text = "-" if tid is None else str(tid)
        acq_text = "-" if acquisition_number == -1 else str(acquisition_number)
        time_text = "-" if not content_time else content_time
        return (
            f"Frame {index + 1}/{total} | Trigger={trigger_text} | "
            f"TID={tid_text} | Acq={acq_text} | ContentTime={time_text}"
        )

    @staticmethod
    def _component_key(ds: pydicom.dataset.Dataset) -> Tuple[Any, ...]:
        image_type = tuple(getattr(ds, "ImageType", []))
        return (
            getattr(ds, "SeriesInstanceUID", ""),
            getattr(ds, "SeriesDescription", ""),
            image_type,
            getattr(ds, "SequenceName", ""),
        )

    @staticmethod
    def _component_label(key: Tuple[Any, ...]) -> str:
        _, series_description, image_type, sequence_name = key
        type_parts = [str(part) for part in image_type if str(part).strip()]
        description = str(series_description).strip()
        sequence = str(sequence_name).strip()
        if description and type_parts:
            return f"{description} | {'/'.join(type_parts)}"
        if description:
            return description
        if type_parts:
            return "/".join(type_parts)
        if sequence:
            return sequence
        return "Default Component"

    @staticmethod
    def _component_role(key: Tuple[Any, ...]) -> str:
        _, series_description, image_type, sequence_name = key
        tokens = [str(part).strip().upper() for part in image_type if str(part).strip()]
        text = " ".join([str(series_description).upper(), *tokens, str(sequence_name).upper()])
        if "PHASE" in text or any(token == "P" for token in tokens):
            return "phase"
        if "VELOCITY" in text or "VENC" in text:
            return "velocity"
        if any(token in {"M", "MAG", "MAGNITUDE", "M_FFE", "M_PCA"} for token in tokens):
            return "magnitude"
        return "other"

    @staticmethod
    def _component_velocity_axis(key: Tuple[Any, ...]) -> str | None:
        _, series_description, _, sequence_name = key
        text = f"{series_description} {sequence_name}".upper()
        normalized = (
            text.replace("|", " ")
            .replace("/", " ")
            .replace("\\", " ")
            .replace("_", " ")
            .replace("-", " ")
            .replace(",", " ")
        )
        tokens = set(normalized.split())
        aliases = {
            "RL": {"RL", "VX", "RIGHTLEFT", "RIGHT", "LEFT"},
            "AP": {"AP", "VY", "ANTERIORPOSTERIOR", "ANTERIOR", "POSTERIOR"},
            "FH": {"FH", "HF", "VZ", "FOOTHEAD", "HEADFOOT", "FOOT", "HEAD"},
        }
        matches = [axis for axis, names in aliases.items() if tokens.intersection(names)]
        return matches[0] if len(matches) == 1 else None

    @staticmethod
    def _read_pixel_array(ds: pydicom.dataset.Dataset) -> np.ndarray:
        try:
            pixels = np.asarray(ds.pixel_array, dtype=np.float32)
            slope = DicomLoader._safe_float(getattr(ds, "RescaleSlope", 1.0), 1.0)
            intercept = DicomLoader._safe_float(getattr(ds, "RescaleIntercept", 0.0), 0.0)
            return pixels * slope + intercept
        except Exception as e:
            raise ValueError(f"Failed to read DICOM pixel data: {e}. Check compression (GDCM/pylibjpeg required).")

    @staticmethod
    def _iter_pixel_frames(ds: pydicom.dataset.Dataset, pixels: np.ndarray) -> List[Tuple[int, np.ndarray]]:
        samples_per_pixel = DicomLoader._safe_int(getattr(ds, "SamplesPerPixel", 1), 1)
        if samples_per_pixel != 1:
            return []
        if pixels.ndim == 2:
            return [(0, pixels)]
        if pixels.ndim == 3:
            declared = DicomLoader._safe_int(getattr(ds, "NumberOfFrames", pixels.shape[0]), pixels.shape[0])
            frame_count = max(1, min(declared, pixels.shape[0]))
            return [(idx, pixels[idx]) for idx in range(frame_count)]
        return []

    @staticmethod
    def _spatial_key(slice_pos: float, tolerance_mm: float = 0.01) -> int:
        return int(round(float(slice_pos) / tolerance_mm))

    @staticmethod
    def _frame_key_from_items(items: List[dict[str, Any]]) -> Tuple[Any, ...]:
        if not items:
            return (None, -1.0, -1, "")
        first = sorted(items, key=lambda item: item["temporal_sort"])[0]
        return DicomLoader._frame_key(first["dataset"], first.get("frame_number", 0))

    @staticmethod
    def _build_frame_item_groups(items: List[dict[str, Any]]) -> List[List[dict[str, Any]]]:
        spatial_groups: Dict[int, List[dict[str, Any]]] = defaultdict(list)
        for item in items:
            spatial_groups[DicomLoader._spatial_key(item["slice_pos"])].append(item)

        if not spatial_groups:
            return []

        ordered_spatial_keys = sorted(
            spatial_groups,
            key=lambda key: float(np.mean([item["slice_pos"] for item in spatial_groups[key]])),
        )

        for group in spatial_groups.values():
            group.sort(
                key=lambda item: (
                    item["temporal_sort"],
                    item["instance"],
                    item["file_index"],
                    item.get("frame_number", 0),
                )
            )

        frame_count = min(len(spatial_groups[key]) for key in ordered_spatial_keys)
        if frame_count <= 0:
            return []

        frame_groups: List[List[dict[str, Any]]] = []
        for frame_idx in range(frame_count):
            frame_items = [spatial_groups[key][frame_idx] for key in ordered_spatial_keys]
            frame_items.sort(
                key=lambda item: (
                    float(item["slice_pos"]),
                    item["instance"],
                    item["file_index"],
                    item.get("frame_number", 0),
                )
            )
            frame_groups.append(frame_items)
        return frame_groups

    @staticmethod
    def _make_volume(
        items: List[dict[str, Any]],
        component_label: str,
        component_role: str,
        velocity_axis: str | None,
        frame_key: Tuple[Any, ...],
        frame_index: int,
        frame_count: int,
    ) -> DicomVolume:
        items.sort(
            key=lambda x: (
                float(x["slice_pos"]),
                int(x["instance"]),
                int(x["file_index"]),
                int(x.get("frame_number", 0)),
            )
        )

        # 2. Extract Geometry from Lead Slice
        first_ds = items[0]["dataset"]
        first_frame = items[0].get("frame_number", 0)
        iop = DicomLoader._image_orientation(first_ds, first_frame)
        px_spacing = DicomLoader._pixel_spacing(first_ds, first_frame)
        sx = DicomLoader._safe_float(px_spacing[1], 1.0)
        sy = DicomLoader._safe_float(px_spacing[0], 1.0)
        
        # Calculate Physical Slice Spacing
        z_positions = sorted(float(item["slice_pos"]) for item in items)
        unique_positions: List[float] = []
        for pos in z_positions:
            if not unique_positions or abs(pos - unique_positions[-1]) > 1e-3:
                unique_positions.append(pos)
        if len(unique_positions) > 1:
            diffs = np.diff(np.array(unique_positions, dtype=np.float64))
            diffs = np.abs(diffs[np.abs(diffs) > 1e-6])
            sz = float(np.median(diffs)) if diffs.size else DicomLoader._slice_spacing_value(first_ds, first_frame)
        else:
            sz = DicomLoader._slice_spacing_value(first_ds, first_frame)
        
        # CRITICAL: Prevent division by zero or singular matrices
        if sx <= 0: sx = 1.0
        if sy <= 0: sy = 1.0
        if sz <= 1e-6: sz = 1.0
        sz = abs(sz)

        # 3. Stack Pixel Data (SOPInstanceUID order is guaranteed by physical sort)
        shapes = [item["pixels"].shape for item in items]
        if len(set(shapes)) != 1:
            raise ValueError("Inconsistent slice shapes detected")

        pixel_data = np.stack(
            [item["pixels"] for item in items],
            axis=0
        ).astype(np.float32, copy=False)
        
        # 4. Extract Orientation Vectors
        x_cos = np.array(iop[:3], dtype=np.float64)
        y_cos = np.array(iop[3:6], dtype=np.float64)

        x_norm = np.linalg.norm(x_cos)
        y_norm = np.linalg.norm(y_cos)
        if x_norm <= 1e-8 or y_norm <= 1e-8:
            x_cos = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            y_cos = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            x_norm = y_norm = 1.0

        x_cos = x_cos / x_norm
        y_cos = y_cos / y_norm

        z_cos = np.cross(x_cos, y_cos)
        z_norm = np.linalg.norm(z_cos)
        if z_norm <= 1e-8:
            z_cos = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            z_cos = z_cos / z_norm

        # 5. Construct Image Data (Pure Index-Space Architecture)
        depth, height, width = pixel_data.shape
        image_data = vtk.vtkImageData()
        image_data.SetDimensions(width, height, depth)
        
        # Geometry is carried natively by vtkImageData when VTK supports direction matrices.
        origin = np.array(DicomLoader._image_position(first_ds, first_frame), dtype=np.float64)
        origin = tuple(origin.tolist())

        image_data.SetSpacing(sx, sy, sz)
        image_data.SetOrigin(0.0, 0.0, 0.0)

        # Copy memory to VTK safely (deep=True) to prevent lifetime crashes
        flat_pixels = np.ascontiguousarray(pixel_data, dtype=np.float32).ravel()
        vtk_array = numpy_to_vtk(flat_pixels, deep=True, array_type=vtk.VTK_FLOAT)
        image_data.GetPointData().SetScalars(vtk_array)

        uses_vtk_direction = False
        if hasattr(image_data, "SetDirectionMatrix"):
            direction = vtk.vtkMatrix3x3()
            for i in range(3):
                direction.SetElement(i, 0, float(x_cos[i]))
                direction.SetElement(i, 1, float(y_cos[i]))
                direction.SetElement(i, 2, float(z_cos[i]))
            try:
                image_data.SetOrigin(origin)
                image_data.SetDirectionMatrix(direction)
                uses_vtk_direction = True
            except Exception:
                image_data.SetOrigin(0.0, 0.0, 0.0)

        # 6. Build 4x4 Affine Matrix (Index -> World LPS)
        # Physical = Origin + Rotation * Spacing * Index
        affine = vtk.vtkMatrix4x4()
        affine.Identity()
        for i in range(3):
            affine.SetElement(i, 0, x_cos[i] * sx)
            affine.SetElement(i, 1, y_cos[i] * sy)
            affine.SetElement(i, 2, z_cos[i] * sz)
            affine.SetElement(i, 3, origin[i])

        image_data.Modified()
        image_data.GetPointData().Modified()

        frame_label = DicomLoader._frame_label(frame_key, frame_index, frame_count)
        return DicomVolume(
            image_data=image_data,
            spacing=(sx, sy, sz),
            origin=tuple(origin),
            dimensions=image_data.GetDimensions(),
            series_uid=str(getattr(first_ds, "SeriesInstanceUID", "unknown")),
            component_label=component_label,
            component_role=component_role,
            velocity_axis=velocity_axis,
            frame_label=frame_label,
            frame_index=frame_index,
            frame_count=frame_count,
            affine_matrix=affine,
            uses_vtk_direction=uses_vtk_direction,
        )

    @staticmethod
    def load_study(directory: str) -> StudyData:
        path = Path(directory)
        if not path.exists() or not path.is_dir():
            raise ValueError("Selected path is not a directory.")

        files = [
            file_path
            for file_path in path.rglob("*")
            if file_path.is_file() and not DicomLoader._should_skip_path(file_path, path)
        ]
        if not files:
            raise ValueError("No files were found in the selected folder.")

        candidates: List[dict[str, Any]] = []
        for idx, file_path in enumerate(files):
            try:
                ds = pydicom.dcmread(str(file_path), force=True)
            except Exception:
                continue

            if "PixelData" not in ds:
                continue

            try:
                pixels = DicomLoader._read_pixel_array(ds)
            except Exception:
                continue

            for frame_number, frame_pixels in DicomLoader._iter_pixel_frames(ds, pixels):
                if frame_pixels.ndim != 2:
                    continue
                candidates.append(
                    {
                        "dataset": ds,
                        "pixels": frame_pixels,
                        "shape": frame_pixels.shape,
                        "file_index": idx,
                        "frame_number": frame_number,
                        "instance": DicomLoader._safe_int(getattr(ds, "InstanceNumber", idx), idx),
                        "slice_pos": DicomLoader._compute_slice_position(ds, idx, frame_number),
                        "frame": DicomLoader._frame_key(ds, frame_number),
                        "temporal_sort": DicomLoader._temporal_sort_key(ds, frame_number, idx),
                        "component": DicomLoader._component_key(ds),
                    }
                )

        if not candidates:
            raise ValueError("No valid DICOM image slices found.")

        # FIX 1 — ensure slice_pos ALWAYS valid
        for c in candidates:
            if np.isnan(c["slice_pos"]):
                c["slice_pos"] = float(c["instance"])

        comp_groups = defaultdict(list)
        for c in candidates:
            comp_groups[c["component"]].append(c)

        component_names: List[str] = []
        frames_by_component: Dict[str, List[DicomVolume]] = {}

        for comp_key, items in comp_groups.items():
            base_label = DicomLoader._component_label(comp_key)
            label = base_label
            if label in frames_by_component:
                suffix = 2
                while f"{base_label} #{suffix}" in frames_by_component:
                    suffix += 1
                label = f"{base_label} #{suffix}"
            component_role = DicomLoader._component_role(comp_key)
            velocity_axis = DicomLoader._component_velocity_axis(comp_key)
            
            frame_groups = DicomLoader._build_frame_item_groups(items)
            volumes: List[DicomVolume] = []
            for idx, frame_items in enumerate(frame_groups):
                f_key = DicomLoader._frame_key_from_items(frame_items)
                vol = DicomLoader._make_volume(
                    frame_items,
                    label,
                    component_role,
                    velocity_axis,
                    f_key,
                    idx,
                    len(frame_groups)
                )
                volumes.append(vol)
            if not volumes:
                continue
            component_names.append(label)
            frames_by_component[label] = volumes
            print(f"Component '{label}': Loaded {len(volumes)} frames. Frame 1 has {volumes[0].dimensions[2]} slices.")

        component_names.sort()
        default_comp = component_names[0] if component_names else ""
        for name in component_names:
            volumes = frames_by_component.get(name, [])
            role = volumes[0].component_role if volumes else "other"
            lowered = name.lower()
            if role == "magnitude" or "m_ffe" in lowered or "magnitude" in lowered or "mag" in lowered:
                default_comp = name
                break

        # Velocity vectors are assembled lazily for the active frame. This avoids
        # allocating every RL/AP/FH vector volume while loading large 4D studies.

        return StudyData(
            component_names=component_names,
            frames_by_component=frames_by_component,
            default_component=default_comp
        )


class RoiAnalyzer:
    def __init__(self, volume: DicomVolume):
        self.volume = volume
        self.valid = False
        
        if volume is None or volume.image_data is None:
            self.data = np.zeros((1, 1, 1), dtype=np.float32)
            self.valid = False
            return
            
        dims = volume.dimensions
        
        scalars = volume.image_data.GetPointData().GetScalars()
        if scalars is None:
            self.data = np.zeros((dims[2], dims[1], dims[0]), dtype=np.float32)
            self.valid = False
            return
            
        scalar_array = vtk_to_numpy(scalars)
        if scalar_array is None:
            self.data = np.zeros((dims[2], dims[1], dims[0]), dtype=np.float32)
            self.valid = False
            return
            
        expected_size = dims[0] * dims[1] * dims[2]
        if scalar_array.size != expected_size:
            self.data = np.zeros((dims[2], dims[1], dims[0]), dtype=np.float32)
            self.valid = False
            return

        # FIX 2: Correct VTK-to-NumPy ordering (Depth, Height, Width)
        self.data = np.ascontiguousarray(scalar_array).reshape((dims[2], dims[1], dims[0]))
        self.valid = True

    def _safe_multiply_point(self, matrix: vtk.vtkMatrix4x4, point: Tuple[float, ...]) -> Tuple[float, float, float]:
        """Local decoupled coordinate transform helper."""
        try:
            res = matrix.MultiplyPoint((*point, 1.0))
            return (res[0], res[1], res[2])
        except Exception:
            return (0.0, 0.0, 0.0)

    def world_to_ijk_float(self, world):
        if self.volume.affine_matrix is None:
            return (0.0, 0.0, 0.0)

        inv = vtk.vtkMatrix4x4()
        inv.DeepCopy(self.volume.affine_matrix)

        # FIX 6: Affine inversion safety
        if abs(inv.Determinant()) < 1e-8:
            return (0.0, 0.0, 0.0)
        try:
            inv.Invert()
        except Exception:
            return (0.0, 0.0, 0.0)

        out = self._safe_multiply_point(inv, world)
        return (float(out[0]), float(out[1]), float(out[2]))

    def world_to_ijk(self, world):
        out = self.world_to_ijk_float(world)

        i, j, k = [int(round(x)) for x in out]

        dims = self.volume.dimensions
        i = max(0, min(i, dims[0] - 1))
        j = max(0, min(j, dims[1] - 1))
        k = max(0, min(k, dims[2] - 1))

        return i, j, k

    def ijk_to_world(self, ijk: Tuple[float, float, float]) -> Tuple[float, float, float]:
        if self.volume.affine_matrix is None:
            return (float(ijk[0]), float(ijk[1]), float(ijk[2]))
        return self._safe_multiply_point(self.volume.affine_matrix, ijk)

    def analyze_ijk(self, ijk_a: Tuple[int, int, int], ijk_b: Tuple[int, int, int]) -> Dict[str, float]:
        if not getattr(self, "valid", False):
            return {"count": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
        imin, imax = sorted((ijk_a[0], ijk_b[0]))
        jmin, jmax = sorted((ijk_a[1], ijk_b[1]))
        kmin, kmax = sorted((ijk_a[2], ijk_b[2]))
        dims = self.volume.dimensions
        imin = max(0, min(dims[0]-1, imin))
        imax = max(0, min(dims[0]-1, imax))
        jmin = max(0, min(dims[1]-1, jmin))
        jmax = max(0, min(dims[1]-1, jmax))
        kmin = max(0, min(dims[2]-1, kmin))
        kmax = max(0, min(dims[2]-1, kmax))
        if kmax < kmin or jmax < jmin or imax < imin:
            return {"count": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
            
        roi = self.data[kmin : kmax + 1, jmin : jmax + 1, imin : imax + 1]
        flat = roi.ravel()
        if flat.size == 0:
            return {"count": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
        return {
            "count": float(flat.size),
            "min": float(np.min(flat)),
            "max": float(np.max(flat)),
            "mean": float(np.mean(flat)),
            "std": float(np.std(flat)),
        }

    def _display_to_world(self, renderer: vtk.vtkRenderer, x: float, y: float, z: float) -> Tuple[float, float, float]:
        renderer.SetDisplayPoint(float(x), float(y), float(z))
        renderer.DisplayToWorld()
        world = renderer.GetWorldPoint()
        w = world[3] if len(world) > 3 else 1.0
        if abs(w) > 1e-8:
            return (world[0] / w, world[1] / w, world[2] / w)
        return (world[0], world[1], world[2])

    def display_to_ijk_on_slice(
        self,
        renderer: vtk.vtkRenderer,
        x: float,
        y: float,
        slice_axis: int,
        slice_index: float,
    ) -> Tuple[float, float, float]:
        world_near = self._display_to_world(renderer, x, y, 0.0)
        world_far = self._display_to_world(renderer, x, y, 1.0)
        ijk_near = np.array(self.world_to_ijk_float(world_near), dtype=np.float64)
        ijk_far = np.array(self.world_to_ijk_float(world_far), dtype=np.float64)
        ray = ijk_far - ijk_near
        denom = float(ray[slice_axis])
        if abs(denom) <= 1e-8:
            ijk = ijk_near
        else:
            t = (float(slice_index) - float(ijk_near[slice_axis])) / denom
            ijk = ijk_near + t * ray
        ijk[slice_axis] = float(slice_index)
        return (float(ijk[0]), float(ijk[1]), float(ijk[2]))

    def analyze_viewport_roi(
        self,
        renderer: vtk.vtkRenderer,
        rect: Tuple[int, int, int, int],
        slice_axis: int,
        slice_index: int,
    ) -> Dict[str, float]:
        x_min, y_min, x_max, y_max = rect
        corners = [
            self.display_to_ijk_on_slice(renderer, x_min, y_min, slice_axis, slice_index),
            self.display_to_ijk_on_slice(renderer, x_max, y_min, slice_axis, slice_index),
            self.display_to_ijk_on_slice(renderer, x_min, y_max, slice_axis, slice_index),
            self.display_to_ijk_on_slice(renderer, x_max, y_max, slice_axis, slice_index),
        ]

        dims = self.volume.dimensions
        in_plane_axes = [axis for axis in (0, 1, 2) if axis != slice_axis]
        lower = [int(round(slice_index)), int(round(slice_index)), int(round(slice_index))]
        upper = [int(round(slice_index)), int(round(slice_index)), int(round(slice_index))]
        for axis in in_plane_axes:
            values = [pt[axis] for pt in corners]
            lower[axis] = int(np.floor(min(values)))
            upper[axis] = int(np.ceil(max(values)))

        lower[slice_axis] = int(round(slice_index))
        upper[slice_axis] = int(round(slice_index))
        for axis in (0, 1, 2):
            lower[axis] = max(0, min(dims[axis] - 1, lower[axis]))
            upper[axis] = max(0, min(dims[axis] - 1, upper[axis]))
        return self.analyze_ijk(tuple(lower), tuple(upper))


class TransferFunctionWidget(QtWidgets.QWidget):
    changed = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.points = [[0, 0.0], [255, 1.0]]
        self.histogram = None
        self.scalar_range = (0, 255)
        self.setMinimumHeight(110)
        self.setMouseTracking(True)
        self._dragging_idx = -1

    def set_data(self, data, scalar_range):
        self.scalar_range = scalar_range
        if data is None or data.size == 0:
            self.histogram = None
            self.update()
            self.repaint()
            return
            
        counts, _ = np.histogram(data, bins=100, range=scalar_range)
        maxc = np.max(counts)
        self.histogram = counts.astype(float)
        if maxc > 0:
            self.histogram = np.power(self.histogram / maxc, 0.5)
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height()
        painter.fillRect(self.rect(), QtGui.QColor(30, 30, 30))
        if self.histogram is not None:
            painter.setOpacity(0.3)
            bw = w / len(self.histogram)
            for i, val in enumerate(self.histogram):
                bh = val * h
                painter.fillRect(int(i*bw), int(h-bh), int(bw)+1, int(bh), QtGui.QColor(100, 100, 150))
            painter.setOpacity(1.0)
        painter.setPen(QtGui.QPen(QtGui.QColor(0, 170, 255), 2))
        path = QtGui.QPainterPath()
        # FIX 10: Transfer function division safety
        rng = max(self.scalar_range[1] - self.scalar_range[0], 1e-8)
        for i, (val, alpha) in enumerate(self.points):
            x = (val - self.scalar_range[0]) / rng * w
            y = (1.0 - alpha) * h
            if i == 0: path.moveTo(x, y)
            else: path.lineTo(x, y)
        painter.drawPath(path)
        for val, alpha in self.points:
            x = (val - self.scalar_range[0]) / rng * w
            y = (1.0 - alpha) * h
            painter.setBrush(QtGui.QColor(255, 255, 255))
            painter.drawEllipse(QtCore.QPointF(x, y), 4, 4)

    def mousePressEvent(self, event):
        w, h = self.width(), self.height()
        ex, ey = event.position().x(), event.position().y()
        rng = max(self.scalar_range[1] - self.scalar_range[0], 1e-8)
        for i, (val, alpha) in enumerate(self.points):
            x = (val - self.scalar_range[0]) / rng * w
            y = (1.0 - alpha) * h
            if abs(x - ex) < 10 and abs(y - ey) < 10:
                self._dragging_idx = i
                return
        new_val = self.scalar_range[0] + (ex / w) * rng
        new_alpha = max(0.0, min(1.0, 1.0 - (ey / h)))
        self.points.append([new_val, new_alpha])
        self.points.sort(key=lambda x: x[0])
        self.update()
        self.changed.emit(self.points)

    def mouseMoveEvent(self, event):
        if self._dragging_idx != -1:
            w, h = self.width(), self.height()
            ex, ey = event.position().x(), event.position().y()
            rng = self.scalar_range[1] - self.scalar_range[0]
            if rng == 0: rng = 1.0
            new_val = self.scalar_range[0] + (ex / w) * rng
            new_alpha = max(0.0, min(1.0, 1.0 - (ey / h)))
            self.points[self._dragging_idx] = [new_val, new_alpha]
            self.points.sort(key=lambda x: x[0])
            self.update()
            self.changed.emit(self.points)

    def mouseReleaseEvent(self, event):
        if self._dragging_idx != -1:
            self.points.sort(key=lambda x: x[0])
            self._dragging_idx = -1
            self.changed.emit(self.points)

    def redraw(self):
        self.update()


def get_reslice_axes(view):
    m = vtk.vtkMatrix4x4()
    m.Identity()

    if view == "axial":
        # XY plane (normal Z)
        m.DeepCopy((1,0,0,0,
                    0,1,0,0,
                    0,0,1,0,
                    0,0,0,1))

    elif view == "coronal":
        # XZ plane (normal Y)
        m.DeepCopy((1,0,0,0,
                    0,0,1,0,
                    0,-1,0,0,
                    0,0,0,1))

    elif view == "sagittal":
        # YZ plane (normal X)
        m.DeepCopy((0,0,-1,0,
                    1,0,0,0,
                    0,-1,0,0,
                    0,0,0,1))

    return m


class MainWindow(QtWidgets.QMainWindow):

    DARK_STYLE = """
        QMainWindow, QWidget {
            background-color: #1e1e1e;
            color: #e0e0e0;
            font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
        }
        QPushButton {
            background-color: #3d3d3d;
            border: 1px solid #555;
            padding: 5px 15px;
            border-radius: 4px;
            min-height: 25px;
        }
        QPushButton:hover {
            background-color: #4d4d4d;
            border-color: #666;
        }
        QPushButton:pressed {
            background-color: #2d2d2d;
        }
        QPushButton:checked {
            background-color: #007acc;
            color: white;
        }
        QComboBox, QSlider::handle:horizontal {
            background-color: #3d3d3d;
            border: 1px solid #555;
        }
        QComboBox {
            padding: 3px 10px;
            border-radius: 3px;
        }
        QComboBox::drop-down {
            border: none;
        }
        QSlider::groove:horizontal {
            border: 1px solid #444;
            height: 6px;
            background: #222;
            margin: 2px 0;
            border-radius: 3px;
        }
        QSlider::handle:horizontal {
            background: #007acc;
            border: 1px solid #005a9e;
            width: 14px;
            height: 14px;
            margin: -5px 0;
            border-radius: 7px;
        }
        QLabel {
            font-weight: 500;
        }
        #StatusLabel {
            background-color: #252526;
            padding: 8px;
            border-top: 1px solid #333;
            color: #00aaff;
            font-family: 'Consolas', monospace;
        }
    """

    class DownloadThread(QtCore.QThread):
        finished_signal = Signal(str)
        error_signal = Signal(str)

        def run(self):
            process = None
            try:
                # Use Popen for better thread safety (no deadlock on large output)
                process = subprocess.Popen(
                    [sys.executable, "download_sample.py"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    cwd=str(Path(__file__).resolve().parent)
                )
                out, err = process.communicate(timeout=300)
                if process.returncode == 0:
                    self.finished_signal.emit(out)
                else:
                    self.error_signal.emit(err or out)
            except subprocess.TimeoutExpired:
                if process:
                    process.kill()
                self.error_signal.emit("Download timed out")
            except Exception as e:
                self.error_signal.emit(str(e))

    class LoadThread(QtCore.QThread):
        finished_signal = Signal(object, str)
        error_signal = Signal(str)

        def __init__(self, directory: str):
            super().__init__()
            self.directory = directory

        def run(self):
            try:
                study = DicomLoader.load_study(self.directory)
                self.finished_signal.emit(study, self.directory)
            except Exception as e:
                self.error_signal.emit(str(e))

    @staticmethod
    def safe_multiply_point(matrix: vtk.vtkMatrix4x4, point: List[float] | Tuple[float, ...]) -> List[float]:
        # Robust wrapper to prevent crashes in VTK's MultiplyPoint and detect NaN propagation
        if matrix is None:
            return [float(point[0]), float(point[1]), float(point[2])]

        try:
            det = matrix.Determinant()
        except Exception:
            return [float(point[0]), float(point[1]), float(point[2])]

        if abs(det) < 1e-8:
            return [float(point[0]), float(point[1]), float(point[2])]
            
        pt = [float(point[0]), float(point[1]), float(point[2]), 1.0]
        # Check for NaN/Inf in input
        if np.any(np.isnan(pt)) or np.any(np.isinf(pt)):
            return [0.0, 0.0, 0.0]

        out = [0.0, 0.0, 0.0, 0.0]
        matrix.MultiplyPoint(pt, out)
        
        # Check for NaN/Inf in output
        if np.any(np.isnan(out)) or np.any(np.isinf(out)):
            return [0.0, 0.0, 0.0]
            
        return [float(out[0]), float(out[1]), float(out[2])]

    def _get_lps_orientation_matrix(self, orientation: str) -> vtk.vtkMatrix4x4:
        m = vtk.vtkMatrix4x4()
        m.Identity()

        if orientation == "axial":
            # Standard Axial (Right, Anterior, Superior)
            m.DeepCopy([1, 0, 0, 0,
                        0, 1, 0, 0,
                        0, 0, 1, 0,
                        0, 0, 0, 1])

        elif orientation == "coronal":
            # Front View: X remains Right, Y replaced by Z for height
            m.DeepCopy([1, 0, 0, 0,
                        0, 0, 1, 0,
                        0,-1, 0, 0,
                        0, 0, 0, 1])

        elif orientation == "sagittal":
            # Side View: Y becomes new horizontal, Z remains vertical
            m.DeepCopy([0, 0,-1, 0,
                        1, 0, 0, 0,
                        0,-1, 0, 0,
                        0, 0, 0, 1])

        return m

    def configure_mpr_orientation_from_volume(self, volume: DicomVolume) -> None:
        if volume is None or volume.affine_matrix is None:
            return

        voxel_dirs: List[np.ndarray] = []
        for col in range(3):
            v = np.array(
                [volume.affine_matrix.GetElement(row, col) for row in range(3)],
                dtype=np.float64,
            )
            norm = float(np.linalg.norm(v))
            voxel_dirs.append(v / norm if norm > 1e-8 else v)

        # patient axes: 0=RL/LR, 1=AP/PA, 2=FH/HF in DICOM LPS space
        best_perm = max(
            permutations((0, 1, 2)),
            key=lambda perm: sum(abs(voxel_dirs[perm[patient_axis]][patient_axis]) for patient_axis in range(3)),
        )
        patient_axis_to_voxel_axis = {patient_axis: best_perm[patient_axis] for patient_axis in range(3)}

        view_patient_axis = {"sagittal": 0, "coronal": 1, "axial": 2}
        patient_axis_codes = {0: "RL", 1: "AP", 2: "FH"}
        plane_specs = {
            "axial": ("Axial", "RL/AP"),
            "coronal": ("Coronal", "RL/FH"),
            "sagittal": ("Sagittal", "AP/FH"),
        }
        for view, patient_axis in view_patient_axis.items():
            voxel_axis = patient_axis_to_voxel_axis[patient_axis]
            self.orientation_axis[view] = voxel_axis
            viewer = self.mpr_viewers.get(view)
            if viewer is not None:
                viewer.SetSliceOrientation(int(voxel_axis))

        for view, patient_axis in view_patient_axis.items():
            label = self.view_title_labels.get(view)
            if label is not None:
                voxel_axis = self.orientation_axis[view]
                title, plane = plane_specs[view]
                axis_code = patient_axis_codes[patient_axis]
                direction = self.patient_direction_label(voxel_dirs[voxel_axis])
                label.setText(f"{title} Slice | plane {plane} | axis {axis_code} ({direction})")
        self.update_mpr_clipping_planes()

    @staticmethod
    def patient_direction_label(direction: np.ndarray) -> str:
        if direction.size < 3 or float(np.linalg.norm(direction)) <= 1e-8:
            return "unknown"
        dominant = int(np.argmax(np.abs(direction)))
        positive = float(direction[dominant]) >= 0.0
        labels = {
            0: ("R-to-L", "L-to-R"),
            1: ("A-to-P", "P-to-A"),
            2: ("F-to-H", "H-to-F"),
        }
        return labels[dominant][0 if positive else 1]

    def update_mpr_clipping_planes(self) -> None:
        if self.state.volume is None or self.state.volume.affine_matrix is None:
            return
        world_center = self.safe_multiply_point(self.state.volume.affine_matrix, tuple(self.state.ijk))
        for key, plane in self.mpr_clipping_planes.items():
            axis = self.orientation_axis.get(key)
            if axis is None:
                continue
            normal = np.array(
                [self.state.volume.affine_matrix.GetElement(row, axis) for row in range(3)],
                dtype=np.float64,
            )
            norm = float(np.linalg.norm(normal))
            if norm <= 1e-8:
                continue
            normal = normal / norm
            plane.SetOrigin(world_center)
            plane.SetNormal(float(normal[0]), float(normal[1]), float(normal[2]))

    def __init__(self):
        super().__init__()
        self.setWindowTitle("MRI Precision Workstation - 4D MPR & 3D Volume")
        self.resize(1550, 980)
        self.setStyleSheet(self.DARK_STYLE)

        self.study: StudyData | None = None
        self.roi_analyzer: RoiAnalyzer | None = None
        self.vtk_lock = QtCore.QMutex()
        self._slice_sync_in_progress = False
        self._frame_sync_in_progress = False

        self.mpr_viewers: Dict[str, vtk.vtkResliceImageViewer] = {}
        self.mpr_planes: Dict[str, vtk.vtkImageReslice] = {}
        self.mpr_plane_actors: Dict[str, vtk.vtkImageActor] = {}
        self.mpr_clipping_planes: Dict[str, vtk.vtkPlane] = {
            "axial": vtk.vtkPlane(),
            "coronal": vtk.vtkPlane(),
            "sagittal": vtk.vtkPlane()
        }
        self.clipping_enabled = False
        self.orientation_axis = {"axial": 2, "coronal": 1, "sagittal": 0}
        self.view_title_labels: Dict[str, QtWidgets.QLabel] = {}
        self.vtk_widgets: Dict[str, QVTKRenderWindowInteractor] = {}
        self.distance_widgets: Dict[str, vtk.vtkDistanceWidget] = {}
        self.roi_widgets: Dict[str, vtk.vtkBorderWidget] = {}
        self.is_flow_mode: bool = False
        self._is_vtk_ready = False
        self._pipeline_lock = threading.RLock()
        
        self._render_pending = False
        self._render_scheduled = False
        self._suspend_render = False
        
        self.state = AppState()
        self.vol_mgr = VolumeManager(self.state, self)
        self.mpr_mgr = MPRManager(self.state, self.mpr_viewers, self)
        self.flow_mgr = FlowManager(self.state, self)
        self.roi_mgr = ROIManager(self.state, self)

        self._dirty = {
            "volume": False,
            "slice": False,
            "tf": False,
            "volume_render": False,
            "render": False,
        }
        self._last_histogram_volume = None
        
        self._cached_color_tf = vtk.vtkColorTransferFunction()
        self._cached_opacity_tf = vtk.vtkPiecewiseFunction()
        
        self.tf_editor = TransferFunctionWidget()
        self.tf_editor.changed.connect(self.on_tf_changed)

        self.volume_renderer = vtk.vtkRenderer()
        self.volume_actor = vtk.vtkVolume()
        self.marker_actor = vtk.vtkActor()
        self.volume_picker = vtk.vtkVolumePicker() if hasattr(vtk, "vtkVolumePicker") else vtk.vtkCellPicker()
        if hasattr(self.volume_picker, "SetTolerance"):
            self.volume_picker.SetTolerance(0.005)
        self._outline_actor: vtk.vtkActor | None = None
        self._outline_filter: vtk.vtkOutlineFilter | None = None
        self.play_timer = QtCore.QTimer(self)
        self.play_timer.setInterval(180)
        self.play_timer.timeout.connect(self.advance_frame)
        self.flow_glyph_actor = vtk.vtkActor()
        self.glyph_mapper = vtk.vtkPolyDataMapper()
        self.flow_glyph_actor.SetMapper(self.glyph_mapper)
        
        self.flow_streamline_actor = vtk.vtkActor()
        self.stream_mapper = vtk.vtkPolyDataMapper()
        self.flow_streamline_actor.SetMapper(self.stream_mapper)
        
        # FIX 5 & 6: Initialize Glyph + Stream pipeline once (fully configured)
        self.arrow_source = vtk.vtkArrowSource()
        self.arrow_source.Update()
        self.glyph_filter = vtk.vtkGlyph3D()
        self.glyph_filter.SetSourceConnection(self.arrow_source.GetOutputPort())
        self.glyph_filter.SetVectorModeToUseVector()
        self.glyph_filter.SetScaleModeToScaleByVector()
        self.glyph_filter.SetScaleFactor(1.5)
        self.glyph_filter.OrientOn()
        
        # Proper StreamTracer init with all integration params
        self.streamer = vtk.vtkStreamTracer()
        self.streamer.SetIntegrationDirectionToBoth()
        self.streamer.SetMaximumPropagation(200)
        self.streamer.SetComputeVorticity(False)
        # Guard: LENGTH_UNIT not present in all VTK builds
        if hasattr(vtk.vtkStreamTracer, "LENGTH_UNIT"):
            self.streamer.SetIntegrationStepUnit(vtk.vtkStreamTracer.LENGTH_UNIT)
        self.streamer.SetInitialIntegrationStep(0.5)
        self.streamer.SetMinimumIntegrationStep(0.1)
        self.streamer.SetMaximumIntegrationStep(2.0)
        
        # Safe seed source (vtkPointSource is VTK-version safe)
        self.seeds = vtk.vtkPointSource()
        self.seeds.SetCenter(0, 0, 0)
        self.seeds.SetRadius(20)
        self.seeds.SetNumberOfPoints(200)
        self.streamer.SetSourceConnection(self.seeds.GetOutputPort())

        self.volume_renderer.SetBackground(0.05, 0.05, 0.05)
        self.volume_renderer.AddActor(self.flow_glyph_actor)
        self.volume_renderer.AddActor(self.flow_streamline_actor)

        self.last_directory = str(Path.home() / "Music")
        self._build_ui()

    def _build_ui(self) -> None:
        root = QtWidgets.QWidget()
        root_layout = QtWidgets.QVBoxLayout(root)

        # 1. Define all widgets first
        self.load_button = QtWidgets.QPushButton("Load DICOM Folder")
        self.load_button.clicked.connect(self.load_dicom)

        self.download_button = QtWidgets.QPushButton("Download Sample Data")
        self.download_button.clicked.connect(self.download_sample_data)
        self.download_button.setToolTip("Download a public MRI dataset from TCIA/Duke collection")

        self.component_combo = QtWidgets.QComboBox()
        self.component_combo.setEnabled(False)
        self.component_combo.currentTextChanged.connect(self.on_component_changed)

        self.play_button = QtWidgets.QPushButton("Play 4D")
        self.play_button.setCheckable(True)
        self.play_button.setEnabled(False)
        self.play_button.toggled.connect(self.toggle_playback)

        self.window_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.window_slider.setRange(1, 4000)
        self.window_slider.setValue(1200)
        self.window_slider.valueChanged.connect(self.update_window_level)

        self.level_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.level_slider.setRange(-1500, 1500)
        self.level_slider.setValue(40)
        self.level_slider.valueChanged.connect(self.update_window_level)

        self.transfer_combo = QtWidgets.QComboBox()
        self.transfer_combo.addItems(["Soft Tissue", "Bone", "Vascular"])
        self.transfer_combo.currentTextChanged.connect(self.apply_transfer_preset)

        self.distance_checkbox = QtWidgets.QCheckBox("Distance Tool")
        self.distance_checkbox.stateChanged.connect(self.toggle_distance_tools)

        self.roi_checkbox = QtWidgets.QCheckBox("Rectangular ROI")
        self.roi_checkbox.stateChanged.connect(self.toggle_roi_tools)

        self.flow_toggle = QtWidgets.QPushButton("Toggle 4D Flow Analysis")
        self.flow_toggle.setCheckable(True)
        self.flow_toggle.toggled.connect(self.toggle_4d_flow)

        self.clipping_button = QtWidgets.QPushButton("Toggle Clipping")
        self.clipping_button.setCheckable(True)
        self.clipping_button.toggled.connect(self.toggle_clipping)

        # 2. Add widgets to layouts
        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(self.load_button)
        controls.addWidget(self.download_button)
        controls.addSpacing(15)
        controls.addWidget(QtWidgets.QLabel("Component"))
        controls.addWidget(self.component_combo)
        controls.addSpacing(15)
        controls.addWidget(self.play_button)
        controls.addStretch()
        controls.addWidget(QtWidgets.QLabel("Window"))
        controls.addWidget(self.window_slider)
        controls.addWidget(QtWidgets.QLabel("Level"))
        controls.addWidget(self.level_slider)
        controls.addSpacing(15)
        controls.addWidget(QtWidgets.QLabel("Transfer"))
        controls.addWidget(self.transfer_combo)
        controls.addSpacing(15)
        controls.addWidget(self.distance_checkbox)
        controls.addWidget(self.roi_checkbox)
        controls.addSpacing(15)
        controls.addWidget(self.flow_toggle)
        controls.addWidget(self.clipping_button)

        root_layout.addLayout(controls)

        frame_row = QtWidgets.QHBoxLayout()
        self.frame_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.frame_slider.setEnabled(False)
        self.frame_slider.valueChanged.connect(self.on_frame_changed)
        self.frame_label = QtWidgets.QLabel("Frame: n/a")
        frame_row.addWidget(QtWidgets.QLabel("4D Frame"))
        frame_row.addWidget(self.frame_slider)
        frame_row.addWidget(self.frame_label)
        root_layout.addLayout(frame_row)

        slicer_row = QtWidgets.QHBoxLayout()
        self.slice_sliders: Dict[str, QtWidgets.QSlider] = {}
        for key in ["axial", "coronal", "sagittal"]:
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setEnabled(False)
            
            slider.valueChanged.connect(
                lambda value, k=key: self.on_slice_changed(k, value)
            )
            self.slice_sliders[key] = slider

            column = QtWidgets.QVBoxLayout()
            title = QtWidgets.QLabel(f"{key.capitalize()} Slice")
            self.view_title_labels[key] = title
            column.addWidget(title)
            column.addWidget(slider)
            slicer_row.addLayout(column)

        root_layout.addLayout(slicer_row)

        vtk_grid = QtWidgets.QGridLayout()
        for idx, key in enumerate(["axial", "coronal", "sagittal", "volume3d"]):
            widget = QVTKRenderWindowInteractor(root)
            widget.Initialize()
            widget.Start()
            self.vtk_widgets[key] = widget
            vtk_grid.addWidget(widget, idx // 2, idx % 2)
        
        # Perfect 4-quadrant balance (medical workstation style)
        vtk_grid.setSpacing(2)
        vtk_grid.setContentsMargins(0, 0, 0, 0)
        vtk_grid.setRowStretch(0, 1)
        vtk_grid.setRowStretch(1, 1)
        vtk_grid.setColumnStretch(0, 1)
        vtk_grid.setColumnStretch(1, 1)
        
        root_layout.addLayout(vtk_grid)

        # Add Transfer Function Editor to a side panel or bottom
        tf_panel = QtWidgets.QGroupBox("Interactive Transfer Function (Opacity Editor)")
        tf_panel.setMaximumHeight(150)
        tf_layout = QtWidgets.QVBoxLayout(tf_panel)
        tf_layout.addWidget(self.tf_editor)
        root_layout.addWidget(tf_panel)

        self.status_label = QtWidgets.QLabel("Ready. Load a DICOM folder or Download Sample Data to begin.")
        self.status_label.setObjectName("StatusLabel")
        root_layout.addWidget(self.status_label)

        self.setCentralWidget(root)

        self._setup_mpr_viewers()
        self._setup_volume_view()

    def _setup_mpr_viewers(self) -> None:
        # Create a shared grayscale lookup table for pixel-perfect display
        self.grayscale_lut = vtk.vtkLookupTable()
        self.grayscale_lut.SetRange(0, 255)
        self.grayscale_lut.SetValueRange(0.0, 1.0)
        self.grayscale_lut.SetSaturationRange(0.0, 0.0)
        self.grayscale_lut.SetRampToLinear()
        self.grayscale_lut.Build()

        def make_callback(k):
            return lambda obj, evt: self.on_viewer_slice_changed(k)

        def make_cursor_callback(k):
            return lambda obj, evt: self.on_reslice_cursor_changed(k)

        def make_roi_callback(k):
            return lambda obj, evt: self.on_roi_finished(k)

        for key in ["axial", "coronal", "sagittal"]:
            viewer = vtk.vtkResliceImageViewer()

            viewer.SetResliceModeToAxisAligned()
            viewer.SetSliceOrientation(self.orientation_axis.get(key, 2))

            viewer.SetResliceMode(0)  # IMPORTANT: axis-aligned

            # Hide annotations when supported by the installed VTK build.
            if hasattr(viewer, "SetShowAnnotations"):
                viewer.SetShowAnnotations(False)
            viewer.GetRenderer().SetTexturedBackground(False)
            viewer.GetRenderer().RemoveAllViewProps()
            renderer = viewer.GetRenderer()
            if hasattr(renderer, "AutomaticLightRenderOff"):
                renderer.AutomaticLightRenderOff()
            elif hasattr(renderer, "AutomaticLightCreationOff"):
                renderer.AutomaticLightCreationOff()
                
            rw = self.vtk_widgets[key].GetRenderWindow()
            viewer.SetRenderWindow(rw)
            rw.SetWindowName("")
            viewer.SetupInteractor(rw.GetInteractor())
            viewer.AddObserver("SliceChangedEvent", make_callback(key))
            cursor_widget = viewer.GetResliceCursorWidget()
            if cursor_widget:
                cursor_widget.AddObserver("InteractionEvent", make_cursor_callback(key))
                cursor_widget.AddObserver("EndInteractionEvent", make_cursor_callback(key))
            
            # Removed redundant vtkCursor2D. Relying entirely on vtkResliceCursorWidget for crosshairs.
            
            # Pixel-perfect and neutral background settings
            # Dark neutral background, linear interpolation
            viewer.GetRenderer().SetBackground(0.05, 0.05, 0.05)
            viewer.GetImageActor().GetProperty().SetInterpolationTypeToLinear()
            viewer.SetLookupTable(self.grayscale_lut)
            
            self.mpr_viewers[key] = viewer


            distance_widget = vtk.vtkDistanceWidget()
            distance_widget.SetInteractor(self.vtk_widgets[key].GetRenderWindow().GetInteractor())
            dist_rep = vtk.vtkDistanceRepresentation2D()
            # Ensure distance tool reflects physical millimeters (LPS World)
            dist_rep.SetLabelFormat("%g mm")
            distance_widget.SetRepresentation(dist_rep)
            distance_widget.Off()
            self.distance_widgets[key] = distance_widget

            roi_widget = vtk.vtkBorderWidget()
            roi_widget.SetInteractor(self.vtk_widgets[key].GetRenderWindow().GetInteractor())
            roi_rep = vtk.vtkBorderRepresentation()
            roi_rep.SetShowBorderToOn()
            roi_rep.ProportionalResizeOff()
            roi_widget.SetRepresentation(roi_rep)
            roi_widget.AddObserver("EndInteractionEvent", make_roi_callback(key))
            roi_widget.Off()
            self.roi_widgets[key] = roi_widget

            # STEP 7 — Render update force karo
            viewer.GetRenderWindow().Render()

    def _setup_volume_view(self) -> None:
        render_window = self.vtk_widgets["volume3d"].GetRenderWindow()
        render_window.AddRenderer(self.volume_renderer)
        interactor = render_window.GetInteractor()
        style = vtk.vtkInteractorStyleTrackballCamera()
        interactor.SetInteractorStyle(style)
        interactor.SetPicker(self.volume_picker)
        interactor.AddObserver("LeftButtonPressEvent", self.on_volume_left_click)
        self.volume_renderer.SetBackground(0.0, 0.0, 0.0)

        marker_source = vtk.vtkSphereSource()
        marker_source.SetRadius(2.0)
        marker_mapper = vtk.vtkPolyDataMapper()
        marker_mapper.SetInputConnection(marker_source.GetOutputPort())
        self.marker_actor.SetMapper(marker_mapper)
        self.marker_actor.GetProperty().SetColor(1.0, 1.0, 0.0)
        self.volume_renderer.AddActor(self.marker_actor)
        
        # Initialize Clipping Planes (facing standard directions)
        self.mpr_clipping_planes["axial"].SetNormal(0, 0, 1)
        self.mpr_clipping_planes["coronal"].SetNormal(0, 1, 0)
        self.mpr_clipping_planes["sagittal"].SetNormal(1, 0, 0)
        
        # Initialize 3D MPR Planes (Slice Visualization)
        for key, color in [("axial", (1, 0, 0)), ("coronal", (0, 1, 0)), ("sagittal", (1, 1, 0))]:
            actor = vtk.vtkImageActor()
            actor.GetProperty().SetOpacity(0.7)
            self.mpr_plane_actors[key] = actor
            self.volume_renderer.AddActor(actor)
        
    def download_sample_data(self) -> None:
        self.download_button.setEnabled(False)
        QtCore.QMetaObject.invokeMethod(
            self.status_label,
            "setText",
            QtCore.Qt.QueuedConnection,
            QtCore.Q_ARG(str, "Downloading sample dataset... Please wait (this may take a minute).")
        )
        
        self.thread = self.DownloadThread()
        self.thread.finished_signal.connect(self.on_download_finished)
        self.thread.error_signal.connect(self.on_download_error)
        self.thread.start()

    def on_download_finished(self, output: str) -> None:
        self.download_button.setEnabled(True)
        self.status_label.setText("Download complete! Click 'Load DICOM Folder' and select the 'data/sample_series' directory.")
        QtWidgets.QMessageBox.information(self, "Download Complete", "Sample data has been downloaded to 'data/sample_series'.\n\nYou can now load it using the 'Load DICOM Folder' button.")

    def on_download_error(self, error: str) -> None:
        self.download_button.setEnabled(True)
        self.status_label.setText(f"Download failed: {error[:50]}...")
        QtWidgets.QMessageBox.critical(self, "Download Error", f"Failed to download sample data:\n{error}")

    def load_dicom(self) -> None:
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select DICOM Series Folder",
            self.last_directory
        )

        if not directory:
            return

        self.start_dicom_load(directory)

    def start_dicom_load(self, directory: str) -> None:
        self.load_button.setEnabled(False)
        self.download_button.setEnabled(False)
        self.component_combo.setEnabled(False)
        self.play_button.setEnabled(False)
        self.frame_slider.setEnabled(False)
        self.status_label.setText("Loading DICOM study in background... Please wait.")

        self.load_thread = self.LoadThread(directory)
        self.load_thread.finished_signal.connect(self.on_study_loaded)
        self.load_thread.error_signal.connect(self.on_study_load_error)
        self.load_thread.finished.connect(self.load_thread.deleteLater)
        self.load_thread.start()

    def on_study_load_error(self, error: str) -> None:
        self.load_button.setEnabled(True)
        self.download_button.setEnabled(True)
        self.status_label.setText(f"Load failed: {error}")
        QtWidgets.QMessageBox.critical(self, "DICOM Error", error)

    def on_study_loaded(self, study: StudyData, directory: str) -> None:
        try:
            self.study = study
            self.last_directory = directory

            # pick default component
            comp_name = self.study.default_component
            self.state.component = comp_name

            volumes = self.study.frames_by_component.get(comp_name, [])
            if not volumes:
                raise ValueError("No volumes found in study.")

            # Ensure VTK recognizes real voxel size (Physical LPS normalization)
            for v in volumes:
                img = v.image_data
                img.SetSpacing(v.spacing)
                if v.uses_vtk_direction:
                    img.SetOrigin(v.origin)
                else:
                    img.SetOrigin(0.0, 0.0, 0.0)

            self.state.frames = volumes
            self.state.frame_index = 0
            dims = volumes[0].dimensions
            self.state.ijk = [dims[0] // 2, dims[1] // 2, dims[2] // 2]
            self.state.ijk_f = [float(v) for v in self.state.ijk]

            self.set_volume(volumes[0], 0)

            # enable UI
            self.load_button.setEnabled(True)
            self.download_button.setEnabled(True)
            self.component_combo.setEnabled(True)
            self.play_button.setEnabled(len(volumes) > 1)
            self.frame_slider.setEnabled(len(volumes) > 1)

            self.component_combo.blockSignals(True)
            self.component_combo.clear()
            self.component_combo.addItems(self.study.component_names)
            self.component_combo.setCurrentText(comp_name)
            self.component_combo.blockSignals(False)

            # frame slider setup
            self.frame_slider.blockSignals(True)
            self.frame_slider.setRange(0, len(volumes) - 1)
            self.frame_slider.setValue(0)
            self.frame_slider.blockSignals(False)

            # slice sliders setup — update range/value only; connection done once in _setup_ui
            for key, axis in self.orientation_axis.items():
                slider = self.slice_sliders[key]
                slider.blockSignals(True)
                slider.setEnabled(True)
                slider.setRange(0, dims[axis] - 1)
                slider.setValue(self.state.ijk[axis])
                slider.blockSignals(False)

            self.request_render()

            self.status_label.setText("DICOM loaded successfully.")

        except Exception as e:
            self.load_button.setEnabled(True)
            self.download_button.setEnabled(True)
            self.status_label.setText(f"Load failed: {str(e)}")
            QtWidgets.QMessageBox.critical(self, "DICOM Error", str(e))



    def _render_all(self):
        self._dirty["render"] = True
        self.request_render()

    def update_pipeline(self, reason: str = "slice_changed"):
        """Centralized event pipeline for all VTK and UI updates."""
        with QtCore.QMutexLocker(self.vtk_lock):
            if self.state.volume is None:
                return

        if reason in ["volume_changed", "frame_changed"]:
            img = self.state.volume.image_data
            
            # 1. Update Core Visualization Data
            self.mpr_mgr.update_mpr(img)
            self.build_volume_pipeline_once()
            
            # 2. Update Diagnostic Tooling
            self.roi_analyzer = RoiAnalyzer(self.state.volume)
            self._update_histogram_if_needed(img)
            
            # 3. Synchronize Viewports & UI
            self.update_frame_controls()
            self.mpr_mgr.initialize_viewers(reset_camera=(reason == "volume_changed"))
            
            if reason == "volume_changed":
                # Initial slice centering and camera reset handled by mpr_mgr.update_mpr
                pass
                    
            self.apply_transfer_preset(self.transfer_combo.currentText())
            
        elif reason == "slice_changed":
            self.sync_all_views()
            self.flow_mgr.update_sync_marker()

        self.request_render()

    def has_affine(self) -> bool:
        return self.state.volume is not None and self.state.volume.affine_matrix is not None

    def set_state_ijk(self, ijk):
        with QtCore.QMutexLocker(self.vtk_lock):
            self.state.ijk = list(ijk)
            self.state.ijk_f = list(map(float, ijk))
            self._dirty["slice"] = True
            self.request_render()

    def set_volume(self, volume: DicomVolume, frame_index: int = 0):
        self.vol_mgr.set_volume(volume, frame_index)

    def _update_mpr(self, img):
        self.mpr_mgr.update_mpr(img)

    def build_volume_pipeline_once(self):
        if self.state.volume is None:
            return

        img = self.state.volume.image_data
        
        # 1. Initialize Mapper only if needed (Idempotent)
        mapper = self.volume_actor.GetMapper()
        if not mapper:
            mapper = vtkSmartVolumeMapper()
            self.volume_actor.SetMapper(mapper)
            
        set_vtk_input(mapper, img)

        # 2. Hardened Actor Registration
        if not getattr(self, "_volume_added", False):
            self.volume_renderer.AddVolume(self.volume_actor)
            self.volume_renderer.AddActor(self.marker_actor)
            self._volume_added = True
            
        # 3. Detailed Config (Clipping, TF, Flow)
        self.configure_volume_rendering()

    def ensure_velocity_vectors_for_current_frame(self) -> bool:
        if self.study is None or self.state.volume is None:
            return False

        target_vol = self.state.volume
        point_data = target_vol.image_data.GetPointData()
        existing = point_data.GetArray("VelocityVectors")
        if target_vol.vector_data is not None and existing is not None:
            return True

        sources: Dict[str, DicomVolume] = {}
        for volumes in self.study.frames_by_component.values():
            if self.state.frame_index >= len(volumes):
                continue
            volume = volumes[self.state.frame_index]
            if volume.component_role not in {"phase", "velocity"}:
                continue
            if volume.velocity_axis not in {"RL", "AP", "FH"}:
                continue
            if volume.dimensions != target_vol.dimensions:
                continue
            sources[volume.velocity_axis] = volume

        if not all(axis in sources for axis in ("RL", "AP", "FH")):
            return False

        scalars = {
            axis: sources[axis].image_data.GetPointData().GetScalars()
            for axis in ("RL", "AP", "FH")
        }
        if any(array is None for array in scalars.values()):
            return False

        num_points = target_vol.image_data.GetNumberOfPoints()
        if any(array.GetNumberOfTuples() != num_points for array in scalars.values()):
            return False

        arrays = [vtk_to_numpy(scalars[axis]) for axis in ("RL", "AP", "FH")]
        if any(array is None for array in arrays):
            return False

        combined = np.ascontiguousarray(np.stack(arrays, axis=1), dtype=np.float32)
        vtk_vectors = numpy_to_vtk(combined, deep=True, array_type=vtk.VTK_FLOAT)
        vtk_vectors.SetName("VelocityVectors")
        vtk_vectors.SetNumberOfComponents(3)

        old = point_data.GetArray("VelocityVectors")
        if old is not None:
            point_data.RemoveArray("VelocityVectors")
        point_data.AddArray(vtk_vectors)
        point_data.SetVectors(vtk_vectors)
        point_data.SetActiveVectors("VelocityVectors")
        point_data.Modified()

        target_vol.vector_data = vtk_vectors
        return True

    def _update_histogram_if_needed(self, img):
        if self.play_timer.isActive():
            return
            
        # Only recompute if we don't have a histogram or if the volume itself has changed (Study/Component level)
        if self._last_histogram_volume != img:
            self._last_histogram_volume = img
            
            scalar_range = img.GetScalarRange()
            scalars = img.GetPointData().GetScalars()
            if scalars is not None and scalars.GetNumberOfTuples() > 0:
                try:
                    from vtk.util.numpy_support import vtk_to_numpy
                    numpy_data = vtk_to_numpy(scalars)
                except Exception:
                    numpy_data = None
                
                if numpy_data is not None:
                    step = max(10, len(numpy_data) // 50000)
                    sampled = numpy_data[::step]
                    self.tf_editor.set_data(sampled, scalar_range)

    def on_frame_changed(self, value: int):
        if self._frame_sync_in_progress:
            return
        self.vol_mgr.set_frame(value)

    def update_frame_controls(self) -> None:
        if not self.state.frames or not self.state.component:
            return

        frames = self.state.frames
        self._frame_sync_in_progress = True
        try:
            self.frame_slider.setEnabled(len(frames) > 1)
            self.frame_slider.setRange(0, len(frames) - 1)
            self.frame_slider.setValue(self.state.frame_index)
            self.frame_label.setText(frames[self.state.frame_index].frame_label)
        finally:
            self._frame_sync_in_progress = False

    def setup_crisp_mri_rendering(self, volume_property, volume_mapper) -> None:
        """Apply crisp, noise-free MRI rendering settings to the given
        volume_property and volume_mapper.  Call this once the mapper and
        property objects already exist (e.g. from configure_volume_rendering).
        """
        # 1. Shading On – depth cues
        volume_property.ShadeOn()
        volume_property.SetAmbient(0.3)
        volume_property.SetDiffuse(0.8)
        volume_property.SetSpecular(0.5)
        volume_property.SetSpecularPower(40.0)

        # 2. Linear interpolation for smoothness
        volume_property.SetInterpolationTypeToLinear()

        # 3. Force GPU rendering for quality
        try:
            volume_mapper.SetRequestedRenderModeToGPU()
        except Exception:
            pass

        # 4. Scalar Opacity – hide background noise
        opacity_func = vtk.vtkPiecewiseFunction()
        opacity_func.AddPoint(0,   0.00)   # Background noise  → hide
        opacity_func.AddPoint(50,  0.00)   # Soft noise        → hide
        opacity_func.AddPoint(150, 0.20)   # Tissue start
        opacity_func.AddPoint(400, 0.85)   # High intensity / Vessels → solid
        volume_property.SetScalarOpacity(opacity_func)

        # 5. Gradient Opacity – most important for edge clarity
        #    Hides smooth/noisy regions, shows only sharp tissue edges
        gradient_opacity = vtk.vtkPiecewiseFunction()
        gradient_opacity.AddPoint(0,  0.0)  # Low gradient → hide
        gradient_opacity.AddPoint(5,  0.0)  # Low gradient → hide
        gradient_opacity.AddPoint(20, 1.0)  # Sharp edges  → full show
        volume_property.SetGradientOpacity(gradient_opacity)

        # 6. Color Transfer Function – warm MRI vascular look
        color_func = vtk.vtkColorTransferFunction()
        color_func.AddRGBPoint(0,   0.0, 0.0, 0.0)   # Black background
        color_func.AddRGBPoint(100, 0.5, 0.2, 0.1)   # Dark red/brown tissue
        color_func.AddRGBPoint(300, 0.9, 0.6, 0.3)   # Flesh/vascular tone
        color_func.AddRGBPoint(500, 1.0, 0.9, 0.8)   # Bright highlights
        volume_property.SetColor(color_func)

    def configure_volume_rendering(self, reset_camera: bool = False) -> None:
        if self.state.volume is None:
            return

        # 1. Reuse Mapper to prevent OpenGL context churn
        mapper = self.volume_actor.GetMapper()
        if not mapper or not isinstance(mapper, vtkSmartVolumeMapper):
            mapper = vtkSmartVolumeMapper()
            mapper.SetBlendModeToComposite()
            try:
                mapper.SetRequestedRenderModeToGPU()
            except Exception:
                mapper.SetRequestedRenderModeToDefault()
            mapper.SetSampleDistance(0.5)
            self.volume_actor.SetMapper(mapper)
        
        try:
            current = mapper.GetInputDataObject(0, 0)
            if current != self.state.volume.image_data:
                set_vtk_input(mapper, self.state.volume.image_data)
        except Exception:
            set_vtk_input(mapper, self.state.volume.image_data)
        
        # 2. Update Clipping Planes
        mapper.RemoveAllClippingPlanes()
        self.update_mpr_clipping_planes()
        if self.clipping_enabled:
            for plane in self.mpr_clipping_planes.values():
                mapper.AddClippingPlane(plane)

        # 3. Reuse Volume Property
        volume_property = self.volume_actor.GetProperty()
        if not volume_property:
            volume_property = vtk.vtkVolumeProperty()
            self.volume_actor.SetProperty(volume_property)

        # Apply crisp MRI rendering settings (only if not in high-speed playback)
        if reset_camera or not self.play_timer.isActive():
            self.setup_crisp_mri_rendering(volume_property, mapper)

        # 4. 4D Flow Visualization Throttling (Glyphs & Streamlines)
        has_vectors = self.is_flow_mode and self.ensure_velocity_vectors_for_current_frame()
        if has_vectors and (reset_camera or self.state.frame_index % 5 == 0):
            pd = self.state.volume.image_data.GetPointData()
            if pd.GetArray("VelocityVectors") is None:
                pd.AddArray(self.state.volume.vector_data)
            
            pd.SetActiveVectors("VelocityVectors")
            pd.Modified()

            set_vtk_input(self.glyph_filter, self.state.volume.image_data)
            self.glyph_filter.SetInputArrayToProcess(
                0, 0, 0,
                vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS,
                "VelocityVectors"
            )
            self.glyph_filter.SetVectorModeToUseVector()
            self.glyph_filter.SetScaleModeToScaleByMagnitude()
            self.glyph_filter.SetScaleFactor(1.2)
            self.glyph_filter.OrientOn()
            self.glyph_filter.Update()

            self.glyph_mapper.SetInputConnection(self.glyph_filter.GetOutputPort())
            self.glyph_mapper.Update()

            self.flow_glyph_actor.SetVisibility(bool(self.state.volume.vector_data))

            # STREAMLINES
            set_vtk_input(self.streamer, self.state.volume.image_data)
            self.streamer.SetInputArrayToProcess(
                0, 0, 0,
                vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS,
                "VelocityVectors"
            )

            ijk = self.state.ijk
            if self.state.volume.uses_vtk_direction:
                seed_center = self.safe_multiply_point(self.state.volume.affine_matrix, tuple(ijk))
            else:
                sx, sy, sz = self.state.volume.spacing
                seed_center = (float(ijk[0]) * sx, float(ijk[1]) * sy, float(ijk[2]) * sz)
            self.seeds.SetCenter(float(seed_center[0]), float(seed_center[1]), float(seed_center[2]))
            self.seeds.SetRadius(max(self.state.volume.spacing) * 6.0)
            self.seeds.SetNumberOfPoints(200)
            self.seeds.Modified()

            self.streamer.SetSourceConnection(self.seeds.GetOutputPort())

            try:
                self.streamer.Update()
                output_port = self.streamer.GetOutputPort()
                self.stream_mapper.SetInputConnection(output_port)
                self.stream_mapper.Update()
                self.flow_streamline_actor.SetVisibility(bool(self.state.volume.vector_data))
            except Exception:
                self.flow_streamline_actor.SetVisibility(False)

        else:
            self.flow_glyph_actor.SetVisibility(False)
            self.flow_streamline_actor.SetVisibility(False)

        # 5. Apply Global Spatial Orientation.
        # VTK 9+ stores DICOM direction/origin natively on vtkImageData. Older
        # builds fall back to an actor transform derived from the same affine.
        render_matrix = vtk.vtkMatrix4x4()
        render_matrix.Identity()
        if not self.state.volume.uses_vtk_direction:
            render_matrix.DeepCopy(self.state.volume.affine_matrix)
            sx, sy, sz = self.state.volume.spacing
            for i in range(3):
                render_matrix.SetElement(i, 0, render_matrix.GetElement(i, 0) / sx)
                render_matrix.SetElement(i, 1, render_matrix.GetElement(i, 1) / sy)
                render_matrix.SetElement(i, 2, render_matrix.GetElement(i, 2) / sz)
            
        self.volume_actor.SetUserMatrix(render_matrix)
        self.flow_glyph_actor.SetUserMatrix(render_matrix)
        self.flow_streamline_actor.SetUserMatrix(render_matrix)

        # Actor registration is handled robustly in build_volume_pipeline_once
        pass

        # Update Outline
        if self._outline_filter is None:
            self._outline_filter = vtk.vtkOutlineFilter()
            outline_mapper = vtk.vtkPolyDataMapper()
            outline_mapper.SetInputConnection(self._outline_filter.GetOutputPort())
            self._outline_actor = vtk.vtkActor()
            self._outline_actor.SetMapper(outline_mapper)
            self._outline_actor.GetProperty().SetColor(1, 1, 1)
            self.volume_renderer.AddActor(self._outline_actor)

        set_vtk_input(self._outline_filter, self.state.volume.image_data)
        self._outline_actor.SetUserMatrix(render_matrix)

        if reset_camera:
            self.volume_renderer.ResetCamera()
            camera = self.volume_renderer.GetActiveCamera()
            if camera is not None:
                camera.Zoom(1.8) # Increased zoom for the 3D volume box to make it larger
            self.volume_renderer.ResetCameraClippingRange()

        if not self.play_timer.isActive() or reset_camera:
            self.request_render()

    def on_tf_changed(self, points):
        if not points:
            return

        opacity_tf = self._cached_opacity_tf
        opacity_tf.RemoveAllPoints()

        for val, alpha in points:
            opacity_tf.AddPoint(val, alpha)

        self.volume_actor.GetProperty().SetScalarOpacity(opacity_tf)

        self._dirty["tf"] = True
        self.request_render()

    def apply_transfer_preset(self, preset_name: str) -> None:
        if self.state.volume is None:
            return

        prop = self.volume_actor.GetProperty()
        color_tf = self._cached_color_tf
        opacity_tf = self._cached_opacity_tf

        color_tf.RemoveAllPoints()
        opacity_tf.RemoveAllPoints()

        scalar_range = self.state.volume.image_data.GetScalarRange()
        s_min, s_max = scalar_range
        span = s_max - s_min

        if preset_name == "Bone":
            color_tf.AddRGBPoint(s_min, 0, 0, 0)
            color_tf.AddRGBPoint(s_min + 0.4*span, 0.8, 0.8, 0.6)
            color_tf.AddRGBPoint(s_max, 1, 1, 1)
            opacity_tf.AddPoint(s_min, 0.0)
            opacity_tf.AddPoint(s_min + 0.3*span, 0.0)
            opacity_tf.AddPoint(s_min + 0.5*span, 0.4)
            opacity_tf.AddPoint(s_max, 1.0)
        elif preset_name == "Vascular":
            color_tf.AddRGBPoint(s_min, 0, 0, 0)
            color_tf.AddRGBPoint(s_min + 0.1*span, 0.5, 0.0, 0.0)
            color_tf.AddRGBPoint(s_min + 0.3*span, 1.0, 0.2, 0.2)
            color_tf.AddRGBPoint(s_max, 1.0, 0.8, 0.7)
            opacity_tf.AddPoint(s_min, 0.0)
            opacity_tf.AddPoint(s_min + 0.05*span, 0.0)
            opacity_tf.AddPoint(s_min + 0.2*span, 0.5)
            opacity_tf.AddPoint(s_max, 1.0)
        elif preset_name == "Crisp MRI":
            # Warm vascular / tissue look with noise suppression
            color_tf.AddRGBPoint(0,   0.0, 0.0, 0.0)
            color_tf.AddRGBPoint(100, 0.5, 0.2, 0.1)
            color_tf.AddRGBPoint(300, 0.9, 0.6, 0.3)
            color_tf.AddRGBPoint(500, 1.0, 0.9, 0.8)
            opacity_tf.AddPoint(0,   0.00)
            opacity_tf.AddPoint(50,  0.00)
            opacity_tf.AddPoint(150, 0.20)
            opacity_tf.AddPoint(400, 0.85)
            # Also apply gradient opacity for edge clarity
            grad_tf = vtk.vtkPiecewiseFunction()
            grad_tf.AddPoint(0,  0.0)
            grad_tf.AddPoint(5,  0.0)
            grad_tf.AddPoint(20, 1.0)
            prop.SetGradientOpacity(grad_tf)
            prop.ShadeOn()
            prop.SetAmbient(0.3)
            prop.SetDiffuse(0.8)
            prop.SetSpecular(0.5)
            prop.SetSpecularPower(40.0)
            prop.SetInterpolationTypeToLinear()
        else:  # Soft Tissue
            color_tf.AddRGBPoint(s_min, 0.0, 0.0, 0.0)
            color_tf.AddRGBPoint(s_min + 0.2*span, 0.6, 0.6, 0.6)
            color_tf.AddRGBPoint(s_max, 1.0, 1.0, 1.0)
            opacity_tf.AddPoint(s_min, 0.0)
            opacity_tf.AddPoint(s_min + 0.15*span, 0.2)
            opacity_tf.AddPoint(s_min + 0.4*span, 0.5)
            opacity_tf.AddPoint(s_max, 1.0)

        prop.SetColor(color_tf)
        prop.SetScalarOpacity(opacity_tf)
        
        # Synchronize TF Editor points with the preset
        tf_points = []
        for i in range(opacity_tf.GetSize()):
            val = [0.0, 0.0, 0.0, 0.0]  # VTK needs 4-element buffer: [x, opacity, midpoint, sharpness]
            opacity_tf.GetNodeValue(i, val)
            tf_points.append([float(val[0]), float(val[1])])
        
        self.tf_editor.points = tf_points
        self.tf_editor.redraw()
        
        self.request_render()

    def update_window_level(self) -> None:
        if self.state.volume is None:
            return

        window = float(self.window_slider.value())
        level = float(self.level_slider.value())
        self.state.window = window
        self.state.level = level
        for viewer in self.mpr_viewers.values():
            viewer.SetColorWindow(window)
            viewer.SetColorLevel(level)
            
        self.request_render()

    def on_component_changed(self, component_name: str) -> None:
        if not self.study or self.state.volume is None:
            return
            
        volumes = self.study.frames_by_component.get(component_name, [])
        if not volumes:
            return
            
        self.state.component = component_name
        self.state.frames = volumes
        self.set_volume(volumes[0], 0)



    def toggle_playback(self, checked: bool) -> None:
        if checked:
            self.play_timer.start()
            self.play_button.setText("Pause 4D")
        else:
            self.play_timer.stop()
            self.play_button.setText("Play 4D")
    def set_frame(self, index: int):
        self.vol_mgr.set_frame(index)

    def advance_frame(self) -> None:
        self.vol_mgr.advance_frame()

    def on_slice_changed(self, key: str, value: int) -> None:
        if self.state.volume is None or self._slice_sync_in_progress:
            return
        axis = self.orientation_axis[key]
        curr = list(self.state.ijk)
        curr[axis] = int(value)
        self.set_state_ijk(curr)
        self.update_pipeline(reason="slice_changed")

    def on_viewer_slice_changed(self, key: str) -> None:
        if self.state.volume is None or self._slice_sync_in_progress:
            return
        axis = self.orientation_axis[key]
        curr = list(self.state.ijk)
        curr[axis] = int(self.mpr_viewers[key].GetSlice())
        self.set_state_ijk(curr)
        self.update_pipeline(reason="slice_changed")

    def on_reslice_cursor_changed(self, key: str) -> None:
        if self.state.volume is None or self._slice_sync_in_progress or self.roi_analyzer is None:
            return
        viewer = self.mpr_viewers.get(key)
        if viewer is None:
            return
        cursor = viewer.GetResliceCursor()
        if cursor is None:
            return

        center = cursor.GetCenter()
        if not center or not all(np.isfinite(v) for v in center[:3]):
            return

        ijk_float = list(self.roi_analyzer.world_to_ijk_float((center[0], center[1], center[2])))
        dims = self.state.volume.dimensions
        ijk_int: List[int] = []
        for axis in (0, 1, 2):
            ijk_float[axis] = max(0.0, min(float(dims[axis] - 1), ijk_float[axis]))
            ijk_int.append(int(round(ijk_float[axis])))

        if ijk_int == self.state.ijk:
            return

        with QtCore.QMutexLocker(self.vtk_lock):
            self.state.ijk = ijk_int
            self.state.ijk_f = ijk_float
            self._dirty["slice"] = True

        self.sync_all_views(source=key)
        self.update_sync_marker()

    def sync_all_views(self, source: str | None = None):
        if self.state.volume is None:
            return

        ijk = self.state.ijk

        # update sliders safely
        self._slice_sync_in_progress = True
        try:
            for key, slider in self.slice_sliders.items():
                axis = self.orientation_axis[key]
                val = ijk[axis]

                slider.blockSignals(True)
                slider.setValue(val)
                slider.blockSignals(False)

            # update MPR centers
            if not self.has_affine():
                return

            world_pos = self.safe_multiply_point(
                self.state.volume.affine_matrix, tuple(ijk)
            )

            for key, viewer in self.mpr_viewers.items():
                axis = self.orientation_axis[key]
                target_slice = max(0, min(ijk[axis], self.state.volume.dimensions[axis] - 1))
                if viewer.GetSlice() != target_slice:
                    viewer.SetSlice(int(target_slice))
                cursor = viewer.GetResliceCursor()
                if cursor:
                    cursor.SetCenter(world_pos)
                    cursor.Update()

            self.update_mpr_clipping_planes()

        finally:
            self._slice_sync_in_progress = False

        self._dirty["render"] = True
        self.request_render()

    def toggle_distance_tools(self, state: int) -> None:
        self.roi_mgr.toggle_distance_tools(state)

    def toggle_roi_tools(self, state: int) -> None:
        self.roi_mgr.toggle_roi_tools(state)

    def toggle_4d_flow(self, checked: bool) -> None:
        self.flow_mgr.toggle_4d_flow(checked)

    def toggle_clipping(self, checked: bool) -> None:
        self.clipping_enabled = bool(checked)
        if self.state.volume is not None:
            self.configure_volume_rendering()
        state = "enabled" if self.clipping_enabled else "disabled"
        self.status_label.setText(f"3D clipping {state}.")

    def update_sync_marker(self) -> None:
        self.flow_mgr.update_sync_marker()

    def request_render(self):
        if self._suspend_render:
            return

        self._dirty["render"] = True

        if self._render_scheduled:
            return

        self._render_scheduled = True
        QtCore.QTimer.singleShot(16, self._render_tick)  # ~60 FPS cap

    def _render_tick(self):
        self._render_scheduled = False

        if not self._dirty["render"]:
            return

        self._dirty["render"] = False

        try:
            # Only render MPR views
            for viewer in self.mpr_viewers.values():
                viewer.GetRenderWindow().Render()

            # 3D view
            if "volume3d" in self.vtk_widgets:
                self.vtk_widgets["volume3d"].GetRenderWindow().Render()

        except Exception:
            pass

    def on_volume_left_click(self, obj, event: str) -> None:
        interactor = obj
        if self.state.volume is None or self.roi_analyzer is None:
            interactor.GetInteractorStyle().OnLeftButtonDown()
            return
        
        # Absolute LPS localized picking
        click_pos = interactor.GetEventPosition()
        self.volume_picker.Pick(click_pos[0], click_pos[1], 0, self.volume_renderer)
        
        if self.volume_picker.GetVolume() and self.volume_picker.GetCellId() != -1:
            p = self.volume_picker.GetPickPosition()
            if not all(np.isfinite(v) for v in p):
                return
            ijk = self.roi_analyzer.world_to_ijk(p)
            self.set_state_ijk(ijk)
            self.sync_all_views(source="volume3d")
            self.update_sync_marker()
            return

        interactor.GetInteractorStyle().OnLeftButtonDown()

    def on_roi_finished(self, key: str) -> None:
        self.roi_mgr.on_roi_finished(key)


import sys
from PySide6 import QtWidgets

def main() -> int:
    print("Application starting...")

    app = QtWidgets.QApplication(sys.argv)
    print("QApplication created.")

    try:
        print("Creating MainWindow...")
        window = MainWindow()
        print("MainWindow created.")

        window.show()
        print("MainWindow shown. Entering event loop.")

        return app.exec()

    except Exception as e:
        print(f"CRITICAL ERROR during initialization: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
