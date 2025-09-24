#!/usr/bin/env python3
import os
import sys
import argparse
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

# local imports
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.append(str(SCRIPT_DIR))
from utils_ppg import (
    load_json,
    extract_valid_scenarios,
    pull_participant_meta,
    get_scenario_bp,
    get_ppg_timeseries,
    resample_ppg_timeseries_ms,
)

def fold_from_guid(guid: str, k: int = 5) -> int:
    """
    Deterministic subject-exclusive fold assignment based on GUID hash.
    """
    if not guid:
        guid = "MISSING"
    h = hashlib.md5(guid.encode("utf-8")).hexdigest()
    return int(h, 16) % k

def discover_json_files(root: Path) -> List[Path]:
    """Recursively find all *.json under root."""
    return [p for p in root.rglob("*.json") if p.is_file()]

def find_video_path(root: Path, filename: str) -> Optional[Path]:
    """
    Try to locate the video file somewhere under root (name match).
    This lets you build manifests even if MP4s aren't fully synced yet.
    """
    if not filename:
        return None
    direct = root / filename
    if direct.exists():
        return direct
    # fallback search (can be O(N))
    for p in root.rglob(filename):
        if p.is_file():
            return p
    return None

def main():
    ap = argparse.ArgumentParser(
        description="Build window-level PPG manifests from VitalVideos JSON."
    )
    ap.add_argument("--root", required=True, type=str,
                    help="Root directory containing JSON + MP4 files (after FTP sync).")
    ap.add_argument("--outdir", required=True, type=str,
                    help="Output directory for manifests and npy windows.")
    ap.add_argument("--target_hz", type=int, default=60,
                    help="PPG resample rate (Hz). Default 60.")
    ap.add_argument("--win_sec", type=float, default=5.0,
                    help="Window length in seconds. Default 5.")
    ap.add_argument("--hop_sec", type=float, default=2.5,
                    help="Hop length in seconds (overlap). Default 2.5.")
    ap.add_argument("--require_bp", action="store_true",
                    help="If set, only produce windows that have both SBP and DBP.")
    ap.add_argument("--min_points", type=int, default=16,
                    help="Minimum unique PPG points to attempt resampling.")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    npy_dir = outdir / "ppg_windows"
    npy_dir.mkdir(parents=True, exist_ok=True)

    print(f"[i] Scanning for JSON under: {root}")
    json_files = discover_json_files(root)
    print(f"[i] Found {len(json_files)} JSON files")

    rows: List[Dict[str, Any]] = []
    dropped = {
        "no_valid_scenarios": 0,
        "no_ppg_or_too_short": 0,
        "no_video_file": 0,
        "no_bp_when_required": 0,
        "resample_error": 0,
        "too_few_samples_for_windows": 0,
    }

    win_len = int(round(args.win_sec * args.target_hz))
    hop_len = int(round(args.hop_sec * args.target_hz))

    for jfp in tqdm(json_files, desc="Parsing"):
        # Some trees may include a README JSON example—skip anything that isn't a proper record
        try:
            record = load_json(str(jfp))
        except Exception:
            continue

        meta = pull_participant_meta(record)
        guid = meta.get("GUID")
        scenarios = extract_valid_scenarios(record)
        if not scenarios:
            dropped["no_valid_scenarios"] += 1
            continue

        for s in scenarios:
            scen = s["scenario"]
            vid_name = s["video_filename"]
            if not vid_name:
                dropped["no_video_file"] += 1
                continue

            video_path = find_video_path(root, vid_name)
            # Store a relative fallback (the filename) if MP4 isn't found yet
            video_path_str = str(video_path) if video_path else str(Path(vid_name))

            sbp, dbp = get_scenario_bp(scen)
            if args.require_bp and (sbp is None or dbp is None):
                dropped["no_bp_when_required"] += 1
                continue

            ppg_ts = get_ppg_timeseries(scen)
            if not ppg_ts:
                dropped["no_ppg_or_too_short"] += 1
                continue

            try:
                ppg_resamp, eff_hz = resample_ppg_timeseries_ms(
                    ppg_ts, target_hz=args.target_hz, min_points=args.min_points
                )
            except Exception:
                dropped["resample_error"] += 1
                continue

            if len(ppg_resamp) < win_len:
                dropped["too_few_samples_for_windows"] += 1
                continue

            starts = np.arange(0, len(ppg_resamp) - win_len + 1, hop_len, dtype=int)
            for start in starts:
                end = start + win_len
                window = ppg_resamp[start:end]

                win_id = f"{guid}_{s['scenario_index']}_{start:07d}"
                npy_path = npy_dir / f"{win_id}.npy"
                np.save(npy_path, window)

                rows.append({
                    "guid": guid,
                    "fold5": fold_from_guid(guid, 5),
                    "json_path": str(jfp),
                    "scenario_index": s["scenario_index"],
                    "video_path": video_path_str,   # may be unresolved; OK
                    "ppg_npy": str(npy_path),
                    "sbp": float(sbp) if sbp is not None else None,
                    "dbp": float(dbp) if dbp is not None else None,
                    "age": meta.get("age"),
                    "gender": meta.get("gender"),
                    "fitzpatrick": meta.get("fitzpatrick"),
                    "location": meta.get("location"),
                    "environment": meta.get("environment"),
                    "target_hz": eff_hz,
                    "win_sec": float(args.win_sec),
                    "hop_sec": float(args.hop_sec),
                    "start_idx": int(start),
                    "end_idx": int(end),
                    "n_samples": int(len(window)),
                })

    if not rows:
        print("[!] No rows produced. Drop reasons:", dropped)
        return

    df = pd.DataFrame(rows)

    all_parquet = outdir / "windows_all.parquet"
    df.to_parquet(all_parquet, index=False)
    print(f"[✓] Wrote: {all_parquet}")

    for f in sorted(df["fold5"].unique()):
        fdf = df[df["fold5"] == f].copy()
        outp = outdir / f"windows_fold{f}.parquet"
        fdf.to_parquet(outp, index=False)
        print(f"[✓] Wrote: {outp}")

    summ = df.groupby(["guid", "fold5"]).size().reset_index(name="n_windows")
    summ_out = outdir / "participants_summary.csv"
    summ.to_csv(summ_out, index=False)
    print(f"[✓] Wrote: {summ_out}")

    print("\n[i] Drop reasons:", dropped)

if __name__ == "__main__":
    main()
