"""
fetch_data.py
-------------
Reproducibly fetches real, publicly accessible Steam concurrent player time-series
data from SteamCharts (backed by Valve's official Steam Web API:
ISteamUserStats/GetNumberOfCurrentPlayers) for:
  1. Counter-Strike 2 (AppID 730)     -> Analysis 1 (Fourier Spectral Analysis)
  2. Elden Ring       (AppID 1245620) -> Analysis 2 (First-Order ODE Decay)

Saves both frozen raw CSV snapshots and mathematically preprocessed CSV datasets
in `data/`, and prints full diagnostic summaries (row counts, UTC date ranges,
sampling intervals, missing values, duplicates, and Steam maintenance anomalies).
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests

# Project paths (relative to repository root)
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"

APPS = {
    "cs2": {
        "name": "Counter-Strike 2",
        "appid": 730,
        "url": "https://steamcharts.com/app/730/chart-data.json",
    },
    "elden_ring": {
        "name": "Elden Ring",
        "appid": 1245620,
        "url": "https://steamcharts.com/app/1245620/chart-data.json",
    },
}

# Exact average Gregorian calendar month length: 365.25 / 12 = 30.4375 days
DAYS_PER_MONTH = 30.4375

# Exact 4-week window for Analysis 1: N = 4 * 168 = 672 hours
# Places both daily (f = 1/24, bin k = 28) and weekly (f = 1/168, bin k = 4)
# fundamentals on exact integer DFT bins, minimizing spectral leakage.
FOURIER_WINDOW_HOURS = 672


def ms_to_utc(ms: int) -> datetime:
    """Convert Unix milliseconds to a timezone-aware UTC datetime."""
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)


def fetch_steamcharts_json(url: str) -> list[list[float]]:
    """Make one polite HTTP GET request to SteamCharts' public chart-data endpoint."""
    headers = {
        "User-Agent": (
            "SteamPlayerDynamics-Project/1.0 "
            "(Academic research; single reproducible snapshot)"
        )
    }
    resp = requests.get(url, headers=headers, timeout=20)
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, list) or len(payload) == 0:
        raise ValueError(f"Unexpected empty or non-list JSON payload from {url}")
    return payload


def parse_raw_records(payload: list[list[float]]) -> list[dict]:
    """Convert raw [[unix_ms, players], ...] payload into sorted UTC record dicts."""
    records = []
    for item in payload:
        ts_ms = int(item[0])
        players = float(item[1]) if item[1] is not None else float("nan")
        dt_utc = ms_to_utc(ts_ms)
        records.append(
            {
                "timestamp_ms": ts_ms,
                "timestamp_utc": dt_utc,
                "timestamp_iso": dt_utc.isoformat(),
                "players": players,
            }
        )
    records.sort(key=lambda r: r["timestamp_ms"])
    return records


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    """Write a list of dictionaries to a clean UTF-8 CSV file."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})


def check_basic_integrity(records: list[dict], label: str) -> None:
    """Print integrity diagnostics: count, NaNs, duplicates, bounds, monotonicity."""
    ts_ms = np.array([r["timestamp_ms"] for r in records], dtype=np.int64)
    players = np.array([r["players"] for r in records], dtype=np.float64)
    n_rows = len(records)
    n_na = int(np.isnan(players).sum())
    n_dup = int(len(ts_ms) - len(np.unique(ts_ms)))
    n_neg = int((players < 0).sum())
    is_mono = bool(np.all(np.diff(ts_ms) >= 0))
    print(f"  [{label}] rows={n_rows}, NaNs={n_na}, dup_ts={n_dup}, neg={n_neg}, monotonic={is_mono}")
    print(
        f"  [{label}] UTC range: {records[0]['timestamp_utc'].strftime('%Y-%m-%d %H:%M:%S')} "
        f"-> {records[-1]['timestamp_utc'].strftime('%Y-%m-%d %H:%M:%S')}"
    )
    print(
        f"  [{label}] players: min={np.nanmin(players):,.0f}, "
        f"median={np.nanmedian(players):,.0f}, mean={np.nanmean(players):,.0f}, "
        f"max={np.nanmax(players):,.0f}"
    )


def preprocess_cs2_hourly(raw_records: list[dict]) -> tuple[list[dict], dict]:
    """
    Segment the contiguous recent hourly block from CS2 raw data, linearly resample
    onto an exact 1.000-hour UTC grid (required for uniform-sampling DFT), trim to
    N = 672 hours (exact 4 weeks), and flag Steam Tuesday maintenance dips.
    """
    ts_ms = np.array([r["timestamp_ms"] for r in raw_records], dtype=np.int64)
    dt_hr_all = np.diff(ts_ms) / 3_600_000.0

    # 1. Locate contiguous hourly tail (steps <= 2.5 hours)
    hourly_start = len(raw_records) - 1
    while hourly_start > 0 and dt_hr_all[hourly_start - 1] <= 2.5:
        hourly_start -= 1
    hourly_raw = raw_records[hourly_start:]

    raw_ts_ms = np.array([r["timestamp_ms"] for r in hourly_raw], dtype=np.int64)
    raw_players = np.array([r["players"] for r in hourly_raw], dtype=np.float64)
    raw_dts = np.diff(raw_ts_ms) / 3_600_000.0

    print("\n--- CS2 Raw Hourly Block Diagnostics ---")
    check_basic_integrity(hourly_raw, "CS2 raw hourly")
    print(
        f"  Raw hourly spacing dt (hours): min={raw_dts.min():.4f}, "
        f"mean={raw_dts.mean():.4f}, max={raw_dts.max():.4f}, std={raw_dts.std():.4f}"
    )

    # 2. Construct strictly uniform 1-hour UTC grid strictly inside [t_start, t_end]
    first_dt = hourly_raw[0]["timestamp_utc"]
    last_dt = hourly_raw[-1]["timestamp_utc"]

    # Ceil first_dt to next whole hour; floor last_dt to current whole hour
    t_grid_start = first_dt.replace(minute=0, second=0, microsecond=0)
    if t_grid_start < first_dt:
        t_grid_start += timedelta(hours=1)
    t_grid_end = last_dt.replace(minute=0, second=0, microsecond=0)

    total_grid_hours = int((t_grid_end - t_grid_start).total_seconds() // 3600) + 1
    if total_grid_hours < FOURIER_WINDOW_HOURS:
        raise ValueError(
            f"Only {total_grid_hours} uniform hourly points available; "
            f"need at least {FOURIER_WINDOW_HOURS}."
        )

    grid_dts = [t_grid_start + timedelta(hours=i) for i in range(total_grid_hours)]
    # Keep the final exact N = 672 hours (4 full weeks)
    grid_dts = grid_dts[-FOURIER_WINDOW_HOURS:]
    grid_sec = np.array([dt.timestamp() for dt in grid_dts], dtype=np.float64)
    raw_sec = raw_ts_ms.astype(np.float64) / 1000.0

    # Linear interpolation onto uniform 1-hour UTC timestamps
    interp_players = np.interp(grid_sec, raw_sec, raw_players)

    # 3. Detect sharp 1-hour dip anomalies (e.g., Steam Tuesday maintenance ~22-23 UTC)
    #    Flag observations >20% below the average of immediate left & right neighbors.
    neighbor_avg = np.empty_like(interp_players)
    neighbor_avg[0] = interp_players[1]
    neighbor_avg[-1] = interp_players[-2]
    neighbor_avg[1:-1] = 0.5 * (interp_players[:-2] + interp_players[2:])
    rel_drop = (neighbor_avg - interp_players) / neighbor_avg
    is_anom = rel_drop > 0.20

    clean_rows = []
    for idx, (dt_u, val, rdrop, anom) in enumerate(zip(grid_dts, interp_players, rel_drop, is_anom)):
        clean_rows.append(
            {
                "hour_index": idx,
                "timestamp_utc": dt_u.isoformat(),
                "day_of_week": dt_u.strftime("%A"),
                "players": round(float(val), 2),
                "rel_local_drop": round(float(rdrop), 4),
                "is_anomaly_drop": bool(anom),
            }
        )

    anom_rows = [r for r in clean_rows if r["is_anomaly_drop"]]
    grid_dts_check = np.diff(grid_sec) / 3600.0
    print("\n--- CS2 Clean Uniform Hourly Diagnostics (N = 672, Exact 4 Weeks) ---")
    print(
        f"  Grid range: {grid_dts[0].strftime('%Y-%m-%d %H:%M UTC')} "
        f"-> {grid_dts[-1].strftime('%Y-%m-%d %H:%M UTC')}"
    )
    print(f"  Uniform dt check: min={grid_dts_check.min():.4f}h, max={grid_dts_check.max():.4f}h")
    print(
        f"  Players: min={interp_players.min():,.0f}, mean={interp_players.mean():,.0f}, "
        f"std={interp_players.std():,.0f}, max={interp_players.max():,.0f}"
    )
    print(f"  Sharp 1-hour dip anomalies (>20% below neighbor avg): {len(anom_rows)}")
    for r in anom_rows:
        print(
            f"    - {r['timestamp_utc'][:16].replace('T', ' ')} UTC "
            f"({r['day_of_week']}): {r['players']:,.0f} players "
            f"(drop={r['rel_local_drop']*100:.1f}%)"
        )

    diagnostics = {
        "raw_hourly_rows": int(len(hourly_raw)),
        "raw_dt_min_hr": round(float(raw_dts.min()), 4),
        "raw_dt_mean_hr": round(float(raw_dts.mean()), 4),
        "raw_dt_max_hr": round(float(raw_dts.max()), 4),
        "clean_rows": int(len(clean_rows)),
        "clean_start_utc": grid_dts[0].isoformat(),
        "clean_end_utc": grid_dts[-1].isoformat(),
        "anomaly_count": int(len(anom_rows)),
        "anomalies": anom_rows,
    }
    return clean_rows, diagnostics


def preprocess_elden_ring_monthly(raw_records: list[dict]) -> tuple[list[dict], dict]:
    """
    Extract the historical monthly block from Elden Ring raw data, anchor t = 0
    at the March 2022 launch peak, compute exact fractional months
    (days / 30.4375), and label pre-peak, organic fit window (Mar-Nov 2022),
    and out-of-sample (Dec 2022 onward) observations.
    """
    ts_ms = np.array([r["timestamp_ms"] for r in raw_records], dtype=np.int64)
    forward_dt_hr = np.diff(ts_ms) / 3_600_000.0
    transition_idxs = np.where(forward_dt_hr < 600.0)[0]
    monthly_end_idx = int(transition_idxs[0]) if len(transition_idxs) > 0 else len(raw_records) - 1
    monthly_raw = raw_records[: monthly_end_idx + 1]

    # Locate March 2022 launch peak as t = 0
    peak_candidates = [r for r in monthly_raw if r["timestamp_utc"].strftime("%Y-%m") == "2022-03"]
    if len(peak_candidates) != 1:
        raise ValueError("Expected exactly one '2022-03' record for Elden Ring launch peak.")
    t0_utc = peak_candidates[0]["timestamp_utc"]
    p0_peak = float(peak_candidates[0]["players"])

    clean_rows = []
    for r in monthly_raw:
        ym = r["timestamp_utc"].strftime("%Y-%m")
        days_since = (r["timestamp_utc"] - t0_utc).total_seconds() / 86_400.0
        t_months = days_since / DAYS_PER_MONTH
        if ym < "2022-03":
            phase = "pre_peak"
        elif ym <= "2022-11":
            phase = "fit_window"
        else:
            phase = "out_of_sample"
        clean_rows.append(
            {
                "timestamp_utc": r["timestamp_iso"],
                "year_month": ym,
                "days_since_peak": round(days_since, 4),
                "t_months": round(t_months, 6),
                "players": int(round(r["players"])),
                "phase": phase,
            }
        )

    fit_rows = [r for r in clean_rows if r["phase"] == "fit_window"]
    oos_rows = [r for r in clean_rows if r["phase"] == "out_of_sample"]

    print("\n--- Elden Ring Clean Monthly Diagnostics ---")
    print(
        f"  Total monthly records: {len(clean_rows)} "
        f"({clean_rows[0]['year_month']} -> {clean_rows[-1]['year_month']})"
    )
    print(
        f"  Pre-peak rows: {sum(r['phase']=='pre_peak' for r in clean_rows)} | "
        f"Fit-window rows (Mar-Nov 2022): {len(fit_rows)} | "
        f"Out-of-sample rows (Dec 2022+): {len(oos_rows)}"
    )
    print(f"  Anchor t = 0 UTC: {t0_utc.strftime('%Y-%m-%d %H:%M:%S UTC')} (players = {p0_peak:,.0f})")
    print("  Fit-window observations (exact fractional months = days / 30.4375):")
    for r in fit_rows:
        print(
            f"    {r['year_month']} | days={r['days_since_peak']:6.1f} | "
            f"t={r['t_months']:7.4f} mo | players={r['players']:>9,d}"
        )

    diagnostics = {
        "monthly_rows": int(len(clean_rows)),
        "first_month": clean_rows[0]["year_month"],
        "last_month": clean_rows[-1]["year_month"],
        "t0_utc": t0_utc.isoformat(),
        "p0_launch_peak": p0_peak,
        "fit_window_rows": int(len(fit_rows)),
        "out_of_sample_rows": int(len(oos_rows)),
    }
    return clean_rows, diagnostics


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fetch_utc = datetime.now(timezone.utc).isoformat()
    print("=" * 76)
    print(f"STEAMCHARTS DATA ACQUISITION & DIAGNOSTICS | UTC: {fetch_utc}")
    print("=" * 76)

    metadata: dict[str, object] = {"fetched_utc": fetch_utc, "apps": {}}
    raw_store: dict[str, list[dict]] = {}

    for key, info in APPS.items():
        print(f"\nFetching {info['name']} (AppID {info['appid']}) from {info['url']} ...")
        payload = fetch_steamcharts_json(info["url"])
        records = parse_raw_records(payload)
        raw_path = DATA_DIR / f"{key}_raw.csv"
        write_csv(
            raw_path,
            ["timestamp_ms", "timestamp_iso", "players"],
            records,
        )
        check_basic_integrity(records, f"{info['name']} RAW")
        print(f"  Saved raw snapshot -> {raw_path.relative_to(ROOT_DIR)}")
        raw_store[key] = records
        metadata["apps"][key] = {
            "name": info["name"],
            "appid": info["appid"],
            "url": info["url"],
            "raw_rows": int(len(records)),
        }

    # Preprocess CS2 hourly for Analysis 1
    cs2_clean, cs2_diag = preprocess_cs2_hourly(raw_store["cs2"])
    cs2_clean_path = DATA_DIR / "cs2_hourly_clean.csv"
    write_csv(
        cs2_clean_path,
        ["hour_index", "timestamp_utc", "day_of_week", "players", "rel_local_drop", "is_anomaly_drop"],
        cs2_clean,
    )
    print(f"  Saved clean hourly CSV -> {cs2_clean_path.relative_to(ROOT_DIR)}")
    metadata["cs2_hourly_diagnostics"] = cs2_diag

    # Preprocess Elden Ring monthly for Analysis 2
    er_clean, er_diag = preprocess_elden_ring_monthly(raw_store["elden_ring"])
    er_clean_path = DATA_DIR / "elden_ring_monthly_clean.csv"
    write_csv(
        er_clean_path,
        ["timestamp_utc", "year_month", "days_since_peak", "t_months", "players", "phase"],
        er_clean,
    )
    print(f"  Saved clean monthly CSV -> {er_clean_path.relative_to(ROOT_DIR)}")
    metadata["elden_ring_monthly_diagnostics"] = er_diag

    meta_path = DATA_DIR / "fetch_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved metadata -> {meta_path.relative_to(ROOT_DIR)}")
    print("\nData acquisition and preprocessing complete.")


if __name__ == "__main__":
    main()
