import json
import numpy as np
from typing import Dict, List, Tuple, Optional

def load_json(fp: str) -> Dict:
    """Load a ground-truth JSON file into a dict."""
    with open(fp, "r", encoding="utf-8") as f:
        return json.load(f)

def _dedupe_and_sort_timestamps_ms(
    t_ms: np.ndarray, v: np.ndarray, reducer: str = "mean"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Collapse duplicate timestamps and sort by time ascending.

    The pulse oximeter can emit several samples with the same ms timestamp.
    We aggregate those via mean/median/first to ensure strictly increasing x
    for interpolation.
    """
    order = np.argsort(t_ms)
    t_ms = t_ms[order]
    v = v[order]

    uniq, idx_start = np.unique(t_ms, return_index=True)
    agg_vals = np.empty_like(uniq, dtype=float)
    for i in range(len(uniq)):
        start = idx_start[i]
        end = idx_start[i + 1] if i + 1 < len(idx_start) else len(t_ms)
        if reducer == "mean":
            agg_vals[i] = float(np.mean(v[start:end]))
        elif reducer == "median":
            agg_vals[i] = float(np.median(v[start:end]))
        else:  # "first"
            agg_vals[i] = float(v[start])
    return uniq.astype(float), agg_vals

def resample_ppg_timeseries_ms(
    timeseries: List[List[float]],
    target_hz: int = 60,
    min_points: int = 16,
    end_pad: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """
    Convert irregular (ms, value) pairs into a fixed-rate 1-D array at target_hz.

    Steps:
      1) Deduplicate and sort timestamps (ms)
      2) Shift to start at 0 ms
      3) Build uniform ms-grid (1000 / target_hz)
      4) Linear interpolation to the grid

    Returns:
      ppg_resampled (np.ndarray, float32), effective_hz (float)
    """
    if not timeseries or len(timeseries) < min_points:
        raise ValueError("Not enough PPG points to resample")

    arr = np.asarray(timeseries, dtype=float)
    t_ms_raw = arr[:, 0]
    v_raw = arr[:, 1]

    t_ms, v = _dedupe_and_sort_timestamps_ms(t_ms_raw, v_raw, reducer="mean")

    if len(t_ms) < min_points:
        raise ValueError("Not enough unique PPG timestamps after deduplication")

    t0 = t_ms[0]
    t_ms = t_ms - t0
    tmax = t_ms[-1] if end_pad is None else float(end_pad)

    step_ms = 1000.0 / float(target_hz)
    grid = np.arange(0.0, tmax + 1e-6, step_ms, dtype=float)
    y = np.interp(grid, t_ms, v)

    return y.astype(np.float32), float(target_hz)

def extract_valid_scenarios(record: Dict) -> List[Dict]:
    """
    Return scenarios matching the 'clean' criteria and having both PPG and RGB.

    Criteria:
      - position: Sitting
      - facial_movement: No movement
      - talking: N
      - recordings contain both 'ppg' and 'RGB'
    """
    out = []
    for s_idx, scenario in enumerate(record.get("scenarios", [])):
        ss = scenario.get("scenario_settings", {})
        rec = scenario.get("recordings", {})
        if (
            ss.get("position") == "Sitting"
            and ss.get("facial_movement") == "No movement"
            and ss.get("talking") == "N"
            and "RGB" in rec
            and "ppg" in rec
        ):
            out.append({
                "scenario_index": s_idx,
                "scenario": scenario,
                "video_filename": rec["RGB"].get("filename"),
                "has_bp": ("bp_sys" in rec and "bp_dia" in rec),
            })
    return out

def pull_participant_meta(record: Dict) -> Dict:
    """Extract participant- and capture-level metadata."""
    part = record.get("participant", {})
    loc = record.get("location") or {}
    return {
        "GUID": record.get("GUID"),
        "age": _safe_int(part.get("age")),
        "gender": part.get("gender"),
        "fitzpatrick": _safe_int(part.get("fitzpatrick")),
        "time_hhmm": record.get("time"),
        "location": loc.get("location"),
        "environment": loc.get("environment"),
    }

def _safe_int(x):
    try:
        return int(x)
    except Exception:
        return None

def get_scenario_bp(scenario: Dict) -> Tuple[Optional[float], Optional[float]]:
    """Return (SBP, DBP) if available, else (None, None)."""
    rec = scenario.get("recordings", {})
    sbp = rec.get("bp_sys", {}).get("value")
    dbp = rec.get("bp_dia", {}).get("value")
    try:
        return float(sbp), float(dbp)
    except Exception:
        return None, None

def get_ppg_timeseries(scenario: Dict) -> List[List[float]]:
    """Return raw PPG timeseries [[ms, value], ...] for a scenario."""
    rec = scenario.get("recordings", {})
    ppg = rec.get("ppg", {})
    return ppg.get("timeseries", []) or []
