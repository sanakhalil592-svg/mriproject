import os
import pydicom

base_path = "DATASET"
summary = set()

for root, _, files in os.walk(base_path):
    for f in files:
        if f.endswith('.dcm') or 'DICOM' in root or '.' not in f:
            ds = pydicom.dcmread(os.path.join(root, f), force=True)
            if "PixelData" not in ds: continue
            
            suid = getattr(ds, "SeriesInstanceUID", "")
            itype = tuple(getattr(ds, "ImageType", []))
            sdesc = getattr(ds, "SeriesDescription", "")
            trig = getattr(ds, "TriggerTime", "N/A")
            tpos = getattr(ds, "TemporalPositionIdentifier", "N/A")
            acq = getattr(ds, "AcquisitionNumber", "N/A")
            
            summary.add((suid, itype, sdesc))

for s in summary:
    print(s)
