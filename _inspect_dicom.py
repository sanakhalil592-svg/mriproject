"""Determine the exact temporal/spatial structure for proper volume reconstruction."""
import io, sys, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import pydicom
from collections import Counter, defaultdict
import numpy as np

path = r'C:\Users\Hp\Downloads\subject1 (1)\Dicom\AP\DICOM'
files = sorted([f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))])

print(f"Total files: {len(files)}")

# Read all metadata
records = []
for f in files:
    ds = pydicom.dcmread(os.path.join(path, f), force=True)
    itype = tuple(getattr(ds, 'ImageType', []))
    trigger = float(getattr(ds, 'TriggerTime', 0))
    ipp = [float(x) for x in getattr(ds, 'ImagePositionPatient', [0,0,0])]
    inst = int(getattr(ds, 'InstanceNumber', 0))
    records.append({
        'file': f, 'itype': itype, 'trigger': trigger,
        'ipp': ipp, 'instance': inst
    })

# Separate by ImageType 
for itype_name in ['M_FFE', 'M_PCA']:
    subset = [r for r in records if itype_name in r['itype']]
    print(f"\n=== {itype_name}: {len(subset)} slices ===")
    
    # Group by TriggerTime
    by_trigger = defaultdict(list)
    for r in subset:
        by_trigger[r['trigger']].append(r)
    
    triggers = sorted(by_trigger.keys())
    print(f"Unique TriggerTimes: {len(triggers)}")
    print(f"TriggerTime values: {triggers[:30]}")
    print(f"Slices per TriggerTime: {[len(by_trigger[t]) for t in triggers[:10]]}")
    
    if triggers:
        first_trigger = triggers[0]
        first_group = by_trigger[first_trigger]
        # Check unique IPP positions (slice locations)
        positions = [tuple(r['ipp']) for r in first_group]
        unique_positions = len(set(positions))
        print(f"First TriggerTime={first_trigger}: {len(first_group)} slices, {unique_positions} unique positions")
        
        # Show Z positions for first trigger
        z_vals = sorted(set(r['ipp'][2] for r in first_group))
        y_vals = sorted(set(r['ipp'][1] for r in first_group))
        print(f"  Unique Z positions: {len(z_vals)} -> {z_vals[:5]}...{z_vals[-3:]}")
        print(f"  Unique Y positions: {len(y_vals)} -> {y_vals[:5]}...{y_vals[-3:]}")
        
        # The normal is [0,1,0], so the slice direction is Y
        # Compute slice spacing along normal
        iop = [1, 0, 0, 0, 0, -1]
        row_v = np.array(iop[:3], dtype=np.float64)
        col_v = np.array(iop[3:6], dtype=np.float64)
        normal_v = np.cross(row_v, col_v)
        
        positions_along_normal = sorted(set(
            np.dot(np.array(r['ipp']), normal_v) for r in first_group
        ))
        print(f"  Positions along normal ({normal_v}): {len(positions_along_normal)} unique")
        if len(positions_along_normal) > 1:
            diffs = np.diff(positions_along_normal)
            print(f"  Slice spacing: median={np.median(diffs):.3f}mm, range=[{np.min(diffs):.3f}, {np.max(diffs):.3f}]")
