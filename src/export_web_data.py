"""
export_web_data.py
------------------
Exports real, precomputed time-series arrays and model summaries from the frozen
CSV/JSON outputs in `data/` into `docs/assets/web_data.json` and
`docs/assets/web_data.js` for the interactive explorers in `docs/index.html`.

Zero fabricated or synthetic data points are generated: every single observation
and reconstructed curve comes directly from `data/cs2_hourly_clean.csv`,
`data/elden_ring_monthly_clean.csv`, `data/results_fourier.json`, and
`data/results_ode.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import analysis_fourier as af
import analysis_ode as ao

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
ASSETS_DIR = ROOT_DIR / "docs" / "assets"

INTERACTIVE_K_VALUES = [1, 2, 3, 4, 5, 10, 20]


def build_web_payload() -> dict:
    # --- 1. Counter-Strike 2 Hourly Fourier Explorer Data (Final 7 Days = 168 h) ---
    timestamps, p_cs2, anom_mask = af.load_cs2_hourly(DATA_DIR / "cs2_hourly_clean.csv")
    n_total = len(p_cs2)
    mean_p = float(np.mean(p_cs2))
    spec = af.compute_rfft_spectrum(p_cs2 - mean_p, dt=af.DT_HOURS)
    lp_full = af.lowpass_filter(spec["coeffs"], spec["freqs"], af.LOWPASS_CUTOFF_FREQ, n_total, mean_p)

    # Slice the final exact 7 days (168 hourly samples) for interactive inspection
    sl = slice(-168, None)
    ts_7d = timestamps[sl]
    raw_7d = [round(float(v), 1) for v in p_cs2[sl]]
    lp_7d = [round(float(v), 1) for v in lp_full[sl]]
    is_weekend_7d = [dt.weekday() in (5, 6) for dt in ts_7d]
    labels_7d = [dt.strftime("%a %b %d, %H:%M UTC") for dt in ts_7d]
    short_days_7d = [dt.strftime("%a %b %d") for dt in ts_7d]
    iso_7d = [dt.isoformat() for dt in ts_7d]

    reconstructions: dict[str, dict] = {}
    for k_val in INTERACTIVE_K_VALUES:
        recon_full, selected_bins, eratio = af.top_k_reconstruct(
            spec["coeffs"], spec["energy_weights"], k_val, n_total, mean_p
        )
        metrics_full = af.compute_fit_metrics(p_cs2, recon_full)
        reconstructions[str(k_val)] = {
            "k_pairs": k_val,
            "real_params": 2 * k_val + 1,
            "compression_pct": round((1.0 - (2 * k_val + 1) / n_total) * 100.0, 2),
            "energy_pct": round(eratio * 100.0, 2),
            "r2": round(metrics_full["r2"], 5),
            "rmse": round(metrics_full["rmse"], 1),
            "mae": round(metrics_full["mae"], 1),
            "mape_pct": round(metrics_full["mape_pct"], 2),
            "selected_bins": [int(b) for b in selected_bins],
            "values": [round(float(v), 1) for v in recon_full[sl]],
        }

    fourier_summary = json.loads((DATA_DIR / "results_fourier.json").read_text(encoding="utf-8"))

    # --- 2. Elden Ring Monthly ODE Explorer Data (9-Month Fit Window + Fits) ---
    er_rows = ao.load_elden_ring_monthly(DATA_DIR / "elden_ring_monthly_clean.csv")
    fit_rows = [r for r in er_rows if r["phase"] == "fit_window"]
    ode_summary = json.loads((DATA_DIR / "results_ode.json").read_text(encoding="utf-8"))

    er_points = [
        {
            "year_month": r["year_month"],
            "days_since_peak": round(float(r["days_since_peak"]), 1),
            "t_months": round(float(r["t_months"]), 4),
            "players": int(round(r["players"])),
        }
        for r in fit_rows
    ]

    return {
        "generated_from": {
            "cs2_csv": "data/cs2_hourly_clean.csv",
            "elden_ring_csv": "data/elden_ring_monthly_clean.csv",
            "fourier_results": "data/results_fourier.json",
            "ode_results": "data/results_ode.json",
        },
        "cs2": {
            "n_total": n_total,
            "mean_players": round(mean_p, 1),
            "k_values": INTERACTIVE_K_VALUES,
            "labels": labels_7d,
            "short_days": short_days_7d,
            "iso_utc": iso_7d,
            "is_weekend": is_weekend_7d,
            "raw": raw_7d,
            "lowpass": lp_7d,
            "reconstructions": reconstructions,
            "top_modes": fourier_summary["top_10_modes"][:6],
        },
        "elden_ring": {
            "p0": int(round(ode_summary["p0_launch_peak"])),
            "points": er_points,
            "unweighted": ode_summary["unweighted_fit"],
            "logspace": ode_summary["logspace_fit"],
            "out_of_sample": {
                "n_months": ode_summary["out_of_sample"]["n_oos_months"],
                "min_players": int(round(ode_summary["out_of_sample"]["all_oos_min"])),
                "quiet_median": int(round(ode_summary["out_of_sample"]["quiet_median_players"])),
                "max_players": int(round(ode_summary["out_of_sample"]["all_oos_max"])),
                "max_month": ode_summary["out_of_sample"]["all_oos_max_month"],
            },
        },
    }


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    payload = build_web_payload()

    json_path = ASSETS_DIR / "web_data.json"
    json_text = json.dumps(payload, indent=2)
    json_path.write_text(json_text, encoding="utf-8")

    # Also write a plain JS wrapper so docs/index.html works seamlessly both on
    # GitHub Pages (HTTPS) and when previewed locally via file:// without CORS errors.
    js_path = ASSETS_DIR / "web_data.js"
    js_path.write_text(
        "// Auto-generated by src/export_web_data.py from frozen data/ snapshots\n"
        f"window.STEAM_PROJECT_DATA = {json.dumps(payload, separators=(',', ':'))};\n",
        encoding="utf-8",
    )

    print(f"Exported web data -> {json_path.relative_to(ROOT_DIR)} ({json_path.stat().st_size:,} bytes)")
    print(f"Exported JS bundle -> {js_path.relative_to(ROOT_DIR)} ({js_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
