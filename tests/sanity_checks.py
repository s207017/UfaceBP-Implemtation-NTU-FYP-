from pathlib import Path
import glob
import numpy as np
import pandas as pd

# ==== hard-coded paths (as requested) ====
DATA_ROOT = "/Users/seunghwanchoi/Documents/Y4S1/FYP/Project Folder/data"
MANIFEST_DIR = "/Users/seunghwanchoi/Documents/Y4S1/FYP/Project Folder/artifacts/vv_small_manifests"
PPG_DIR = f"{MANIFEST_DIR}/ppg_windows"
PARQUET_ALL = f"{MANIFEST_DIR}/windows_all.parquet"
CSV_SUMMARY = f"{MANIFEST_DIR}/participants_summary.csv"

print("Data root:       ", DATA_ROOT)
print("Manifest dir:    ", MANIFEST_DIR)
print("PPG windows dir: ", PPG_DIR)
print("Parquet (all):   ", PARQUET_ALL)
print("Summary CSV:     ", CSV_SUMMARY)
print()

# 1) window sanity
files = sorted(glob.glob(PPG_DIR + "/*.npy"))
print(f"[1] Found {len(files)} windows in {PPG_DIR}")
if files:
    w = np.load(files[0])
    print("    First window:", files[0])
    print("    Shape:", w.shape, "| dtype:", w.dtype, "| min/max:", float(w.min()), float(w.max()))
    if w.shape == (300,):
        print("    ✔ window length OK (300 samples = 5s × 60Hz)")
    else:
        print("    ⚠ unexpected window length (expected 300)")

# 2) parquet stats
print("\n[2] Parquet stats")
df = pd.read_parquet(PARQUET_ALL)
print("    Total rows:", len(df))
print("    Fold counts:\n", df["fold5"].value_counts().sort_index())

top = df.groupby("guid").size().sort_values(ascending=False).head(10)
print("\n    Windows per GUID (top 10):\n", top)

# 3) local video presence
print("\n[3] Local video file presence")
exists = df["video_path"].apply(lambda p: Path(p).exists())
print("    Present/Absent counts:\n", exists.value_counts())
print(f"    % with local video present: {exists.mean()*100:.1f}%")
missing = df.loc[~exists, "video_path"].head(10).to_list()
if missing:
    print("    Example missing video filenames:", missing)

# 4) CSV peek
print("\n[4] participants_summary.csv (head)")
if Path(CSV_SUMMARY).exists():
    print(pd.read_csv(CSV_SUMMARY).head())
else:
    print("    (summary CSV not found)")
