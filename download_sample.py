"""
download_sample.py
------------------

Downloads a sample DICOM MRI series for viewer testing.

Current development focuses on cardiac and multi-planar MRI visualization datasets.

Usage:
    python download_sample.py

Output:
    data/sample_series/*.dcm
"""
from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path

import requests

TCIA_BASE = "https://services.cancerimagingarchive.net/services/v4/TCIA/query"
COLLECTION = "Duke-Breast-Cancer-MRI"
OUTPUT_DIR = Path("data") / "sample_series"
PYDICOM_BASE = "https://raw.githubusercontent.com/pydicom/pydicom-data/master/data_store/data/"
FALLBACK_FILES = [
    "MR-SIEMENS-DICOM-WithOverlays.dcm",
    "MR2_UNCI.dcm",
    "MR2_UNCR.dcm",
    "MR2_J2KI.dcm",
    "MR2_J2KR.dcm",
    "emri_small.dcm",
    "emri_small_big_endian.dcm",
]

TIMEOUT = 180  # seconds per request
MAX_RETRIES = 4


def _get(endpoint: str, params: dict) -> list | dict:
    url = f"{TCIA_BASE}/{endpoint}"
    params = {**params, "format": "json"}
    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, params=params, timeout=TIMEOUT)
            response.raise_for_status()
            return json.loads(response.text)
        except requests.RequestException as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                wait_s = attempt * 3
                print(f"  Request failed (attempt {attempt}/{MAX_RETRIES}), retrying in {wait_s}s...")
                time.sleep(wait_s)
            else:
                break

    raise RuntimeError(f"Failed to query TCIA endpoint: {endpoint}") from last_error


def find_first_series() -> str:
    """Return the SeriesInstanceUID of a suitable short series."""
    print(f"Querying collection: {COLLECTION} ...")
    patients = _get("getPatient", {"Collection": COLLECTION})
    if not patients:
        raise RuntimeError("No patients found in collection.")

    patient_id = patients[0]["PatientID"]
    print(f"  Patient: {patient_id}")

    studies = _get("getPatientStudy", {"Collection": COLLECTION, "PatientID": patient_id})
    if not studies:
        raise RuntimeError(f"No studies found for patient {patient_id}.")

    study_uid = studies[0]["StudyInstanceUID"]
    print(f"  Study: {study_uid}")

    series_list = _get("getSeries", {"Collection": COLLECTION, "StudyInstanceUID": study_uid})
    if not series_list:
        raise RuntimeError(f"No series found for study {study_uid}.")

    # Prefer MR series with reasonable number of images
    mr_series = [s for s in series_list if s.get("Modality") == "MR"]
    chosen = mr_series[0] if mr_series else series_list[0]

    series_uid = chosen["SeriesInstanceUID"]
    image_count = chosen.get("ImageCount", "?")
    print(f"  Series: {series_uid}  ({image_count} images, modality: {chosen.get('Modality')})")
    return series_uid


def download_series(series_uid: str, output_dir: Path) -> None:
    """Download all DICOM files for a series and extract to output_dir."""
    print(f"\nDownloading series {series_uid} ...")
    url = f"{TCIA_BASE}/getImage"
    params = {"SeriesInstanceUID": series_uid}
    last_error: Exception | None = None
    response = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, params=params, timeout=600, stream=True)
            response.raise_for_status()
            break
        except requests.RequestException as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                wait_s = attempt * 5
                print(f"  Download failed (attempt {attempt}/{MAX_RETRIES}), retrying in {wait_s}s...")
                time.sleep(wait_s)
            else:
                raise RuntimeError("Failed to download series archive from TCIA") from last_error

    assert response is not None

    raw = b""
    downloaded = 0
    for chunk in response.iter_content(chunk_size=1024 * 64):
        raw += chunk
        downloaded += len(chunk)
        print(f"  {downloaded // 1024} KB downloaded...", end="\r")

    print(f"\n  Total downloaded: {len(raw) // 1024} KB")

    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        zf.extractall(output_dir)

    dcm_files = list(output_dir.rglob("*.dcm"))
    print(f"  Extracted {len(dcm_files)} DICOM files to: {output_dir}")


def download_fallback_sample(output_dir: Path) -> None:
    """Download public MR DICOM files from pydicom-data if TCIA is unreachable."""
    print("\nTCIA API unreachable. Falling back to pydicom public MR samples...")
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for fname in FALLBACK_FILES:
        url = PYDICOM_BASE + fname
        response = requests.get(url, timeout=TIMEOUT)
        if response.status_code == 200 and len(response.content) > 500:
            (output_dir / fname).write_bytes(response.content)
            print(f"  {fname}  ({len(response.content) // 1024} KB)")
            saved += 1
        else:
            print(f"  SKIP {fname}")
    print(f"  Saved {saved} files to {output_dir}")


def main() -> None:
    try:
        series_uid = find_first_series()
        download_series(series_uid, OUTPUT_DIR)
    except Exception as exc:
        print(f"  Warning: {exc}")
        download_fallback_sample(OUTPUT_DIR)

    print(f"\nDone. Load this folder in the app:\n  {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
