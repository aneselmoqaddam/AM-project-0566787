"""
analysis_fourier.py
-------------------
Analysis 1: Fourier Spectral Analysis, Low-Pass Filtering & Top-K Compression
on Counter-Strike 2 hourly concurrent player counts (N = 672 hours = 4 exact weeks).

Mathematical Methods:
  - Fourier Transform & Signal Analysis:
      1. Frequency Decomposition: Discrete Fourier Transform
         F_k = sum_{n=0}^{N-1} x_n * exp(-i * 2*pi*k*n / N), f_k = k / (N * dt).
      2. Seasonality & Trend Decomposition + Denoising (Low-Pass Filtering):
         Multiply spectrum by H(f) = 1_{|f| <= f_c} with f_c = 1/48 hr^-1 and invert.
      3. Data Compression (Top-K Fourier Modes): Retain only the K highest-energy
         positive-frequency conjugate pairs {+f_k, -f_k} (plus DC mean), evaluated
         via Parseval energy retention E_K, R^2, RMSE, MAE, and compression ratio.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
FIG_DIR = ROOT_DIR / "figures"

# Sampling parameters (strictly uniform hourly UTC grid over 4 exact weeks)
DT_HOURS = 1.0
LOWPASS_CUTOFF_FREQ = 1.0 / 48.0  # f_c = 1/48 hr^-1 (period > 48 hours)


def load_cs2_hourly(csv_path: Path) -> tuple[list[datetime], np.ndarray, np.ndarray]:
    """Load preprocessed uniform hourly CS2 dataset from CSV."""
    timestamps: list[datetime] = []
    players: list[float] = []
    anomalies: list[bool] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            timestamps.append(datetime.fromisoformat(row["timestamp_utc"]))
            players.append(float(row["players"]))
            anomalies.append(row["is_anomaly_drop"].strip().lower() == "true")
    return timestamps, np.array(players, dtype=np.float64), np.array(anomalies, dtype=bool)


def compute_rfft_spectrum(x_centered: np.ndarray, dt: float = 1.0) -> dict:
    """
    Compute the one-sided Discrete Fourier Transform of a real-valued,
    mean-centered time series x_n = P_n - mean(P).

    Returns frequencies f_k, complex coefficients F_k, one-sided physical amplitudes
    A_k, and Parseval-consistent per-bin energy weights E_k so that:
        sum_k E_k == sum_n x_n^2  (exact energy conservation).
    """
    n = len(x_centered)
    # Real-input FFT returns non-negative frequencies k = 0, 1, ..., N/2
    coeffs = np.fft.rfft(x_centered)
    freqs = np.fft.rfftfreq(n, d=dt)  # cycles per hour

    # One-sided physical sinusoid amplitude:
    # For interior bins (0 < k < N/2), each conjugate pair {+f_k, -f_k} represents
    # A_k * cos(2*pi*f_k*t + phi_k) with A_k = (2/N) * |F_k|.
    amplitudes = np.abs(coeffs) / n
    amplitudes[1:-1] *= 2.0

    # Parseval energy per positive-frequency conjugate pair:
    # Total time-domain energy = sum(x_n^2) = (1/N)*(|F_0|^2 + 2*sum_{1..N/2-1}|F_k|^2 + |F_{N/2}|^2)
    energy_weights = (np.abs(coeffs) ** 2) / n
    energy_weights[1:-1] *= 2.0

    return {
        "n": n,
        "coeffs": coeffs,
        "freqs": freqs,
        "amplitudes": amplitudes,
        "energy_weights": energy_weights,
        "total_energy": float(np.sum(energy_weights)),
    }


def lowpass_filter(coeffs: np.ndarray, freqs: np.ndarray, cutoff: float, n: int, mean_val: float) -> np.ndarray:
    """
    Apply an ideal low-pass frequency mask H(f) = 1 for |f| <= f_c, 0 otherwise
    (denoising and trend decomposition), then invert back to time domain.
    """
    mask = freqs <= cutoff + 1e-12
    filtered_coeffs = np.where(mask, coeffs, 0.0 + 0.0j)
    return mean_val + np.fft.irfft(filtered_coeffs, n=n)


def top_k_reconstruct(
    coeffs: np.ndarray,
    energy_weights: np.ndarray,
    k_pairs: int,
    n: int,
    mean_val: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Top-K Fourier compression:
    Explicitly defines K as the number of retained positive-frequency conjugate pairs
    {+f_k, -f_k} (k >= 1) in addition to the DC mean (k = 0).

    Each interior positive-frequency pair stores 2 real numbers (cosine & sine
    coefficients, or amplitude & phase), so total stored real parameters = 2*K + 1.
    """
    pos_indices = np.arange(1, len(coeffs))
    ranked_pos = pos_indices[np.argsort(energy_weights[1:])[::-1]]
    selected_bins = ranked_pos[:k_pairs]

    compressed_coeffs = np.zeros_like(coeffs)
    compressed_coeffs[0] = coeffs[0]  # DC component (0 after mean-centering)
    compressed_coeffs[selected_bins] = coeffs[selected_bins]

    reconstructed = mean_val + np.fft.irfft(compressed_coeffs, n=n)
    total_ac_energy = float(np.sum(energy_weights[1:]))
    retained_energy = float(np.sum(energy_weights[selected_bins]))
    energy_ratio = retained_energy / total_ac_energy
    return reconstructed, selected_bins, energy_ratio


def compute_fit_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute R^2, RMSE, MAE, and MAPE (%) between observed and reconstructed series."""
    residuals = y_true - y_pred
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae = float(np.mean(np.abs(residuals)))
    mape = float(np.mean(np.abs(residuals / y_true)) * 100.0)
    return {"r2": r2, "rmse": rmse, "mae": mae, "mape_pct": mape}


def run_sensitivity_checks(
    p: np.ndarray,
    anomaly_mask: np.ndarray,
    k90: int,
    k95: int,
) -> dict:
    """
    Verify robustness of spectral findings against:
      1. Hann windowing (spectral leakage check)
      2. Linear detrending (slow drift leakage check)
      3. Replacing flagged >20% 1-hour maintenance dips via local linear interpolation
    """
    n = len(p)
    x_centered = p - np.mean(p)

    # 1. Hann-windowed spectrum check
    hann = np.hanning(n)
    hann_spec = compute_rfft_spectrum(x_centered * hann, dt=DT_HOURS)
    hann_top5 = np.argsort(hann_spec["amplitudes"][1:])[::-1][:5] + 1
    hann_top5_periods = [round(1.0 / float(hann_spec["freqs"][k]), 2) for k in hann_top5]

    # 2. Linearly detrended spectrum check
    t_idx = np.arange(n, dtype=float)
    slope, intercept = np.polyfit(t_idx, p, 1)
    x_detrended = p - (slope * t_idx + intercept)
    detrend_spec = compute_rfft_spectrum(x_detrended, dt=DT_HOURS)
    detrend_top5 = np.argsort(detrend_spec["energy_weights"][1:])[::-1][:5] + 1
    detrend_top5_periods = [round(1.0 / float(detrend_spec["freqs"][k]), 2) for k in detrend_top5]

    # 3. Anomaly-interpolated check (Steam Tuesday maintenance dips)
    n_anom = int(anomaly_mask.sum())
    if n_anom > 0:
        p_no_anom = p.copy()
        good = ~anomaly_mask
        p_no_anom[anomaly_mask] = np.interp(t_idx[anomaly_mask], t_idx[good], p[good])
        no_anom_spec = compute_rfft_spectrum(p_no_anom - np.mean(p_no_anom), dt=DT_HOURS)
        _, _, e_k90_clean = top_k_reconstruct(
            no_anom_spec["coeffs"], no_anom_spec["energy_weights"], k90, n, float(np.mean(p_no_anom))
        )
        _, _, e_k95_clean = top_k_reconstruct(
            no_anom_spec["coeffs"], no_anom_spec["energy_weights"], k95, n, float(np.mean(p_no_anom))
        )
    else:
        e_k90_clean = None
        e_k95_clean = None

    return {
        "hann_top5_bins": [int(k) for k in hann_top5],
        "hann_top5_periods_hr": hann_top5_periods,
        "linear_trend_slope_players_per_day": round(float(slope * 24.0), 1),
        "detrended_top5_bins": [int(k) for k in detrend_top5],
        "detrended_top5_periods_hr": detrend_top5_periods,
        "detrended_weekly_bin4_energy_pct": round(
            float(detrend_spec["energy_weights"][4] / np.sum(detrend_spec["energy_weights"][1:]) * 100.0), 2
        ),
        "anomaly_count": n_anom,
        "energy_at_k90_without_anomalies_pct": None if e_k90_clean is None else round(e_k90_clean * 100.0, 2),
        "energy_at_k95_without_anomalies_pct": None if e_k95_clean is None else round(e_k95_clean * 100.0, 2),
    }


def make_figure_1(
    timestamps: list[datetime],
    p: np.ndarray,
    anomaly_mask: np.ndarray,
    spec: dict,
    lp_signal: np.ndarray,
    recon_k95: np.ndarray,
    k90: int,
    k95: int,
    sweep_rows: list[dict],
) -> None:
    """
    Generate publication-quality 2x2 figure exported as PDF + PNG:
      Panel A: 4-week hourly CS2 player counts + Low-Pass trend (f_c = 1/48 hr^-1)
      Panel B: One-sided Fourier Magnitude Spectrum with physical cycle annotations
      Panel C: Zoomed 7-day reconstruction (Raw vs. Top-K95 vs. Low-Pass trend)
      Panel D: Parseval Energy Retention & RMSE vs. retained positive-frequency pairs K
    """
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "stix",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.alpha": 0.22,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
        }
    )

    # Paul Tol's Muted colorblind-safe scientific palette
    c_indigo = "#332288"   # Primary model / spectrum stems / energy curve
    c_teal = "#44AA99"     # Secondary comparison curve / peak markers
    c_rose = "#CC6677"     # Cutoff line / trend / RMSE comparison
    c_wine = "#882255"     # Anomaly markers
    c_gray = "#666666"     # Raw noisy series / neutral annotations
    c_sand = "#DDCC77"     # Subtle low-pass shaded region
    c_cyan = "#88CCEE"     # Subtle weekend shaded region

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.4), dpi=300)
    fig.suptitle(
        "Analysis 1: Fourier Spectral Analysis, Low-Pass Filtering & Top-K Compression (Counter-Strike 2)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
        color="#1A1A1A",
    )

    p_m = p / 1e6
    lp_m = lp_signal / 1e6
    rk_m = recon_k95 / 1e6

    # --- Panel A: Full 4-Week Time Series + Low-Pass Trend ---
    ax = axes[0, 0]
    ax.plot(timestamps, p_m, color=c_gray, lw=0.90, alpha=0.72, label="Raw hourly players (N = 672)")
    ax.plot(timestamps, lp_m, color=c_rose, lw=2.2, label=r"Low-pass trend ($f_c = 1/48\ \mathrm{hr}^{-1}$, $T > 48\mathrm{h}$)")
    anom_idx = np.where(anomaly_mask)[0]
    if len(anom_idx) > 0:
        ax.scatter(
            [timestamps[i] for i in anom_idx],
            p_m[anom_idx],
            color=c_wine,
            s=40,
            zorder=5,
            label=f"Sharp 1h drop anomalies (n={len(anom_idx)})",
        )
    ax.set_title("A. 4-Week Hourly Player Load & Low-Pass Trend")
    ax.set_ylabel("Concurrent Players (millions)")
    ax.set_xlabel("Date (UTC)")
    ax.set_ylim(0.18, 1.54)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
    ax.grid(True)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, edgecolor="#D8DCE2", fontsize=8.3)

    # --- Panel B: One-Sided Fourier Magnitude Spectrum ---
    ax = axes[0, 1]
    freqs = spec["freqs"][1:]
    amps_k = spec["amplitudes"][1:] / 1e3
    mask_view = freqs <= 0.22
    ax.vlines(freqs[mask_view], 0, amps_k[mask_view], color=c_indigo, lw=1.35, alpha=0.90)
    ax.scatter(freqs[mask_view], amps_k[mask_view], color=c_indigo, s=11, alpha=0.88)
    ax.axvline(
        LOWPASS_CUTOFF_FREQ,
        color=c_rose,
        ls="--",
        lw=1.6,
        label=r"Low-pass cutoff $f_c = 1/48\ \mathrm{hr}^{-1}$",
    )
    ax.axvspan(0, LOWPASS_CUTOFF_FREQ, color=c_sand, alpha=0.14)

    y_max = float(np.max(amps_k[mask_view])) * 1.28
    ax.set_ylim(0, y_max)
    peak_annotations = [
        (4, "Weekly\n(168h, k=4)", (0.005, 0.56)),
        (28, "Daily\n(24h, k=28)", (0.068, 0.78)),
        (84, "8h Harmonic\n(k=84)", (0.105, 0.50)),
        (112, "6h Harmonic\n(k=112)", (0.165, 0.34)),
    ]
    for k_bin, label_txt, (tx, ty_frac) in peak_annotations:
        fx = float(spec["freqs"][k_bin])
        ay = float(spec["amplitudes"][k_bin]) / 1e3
        ax.scatter([fx], [ay], color=c_teal, edgecolor="white", lw=0.6, s=46, zorder=5)
        ax.annotate(
            f"{label_txt}\n({ay:.0f}k)",
            xy=(fx, ay),
            xytext=(tx, ty_frac * y_max),
            fontsize=8.3,
            fontweight="bold",
            color="#1A1A1A",
            arrowprops={"arrowstyle": "->", "color": c_teal, "lw": 1.1, "shrinkA": 2, "shrinkB": 4},
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": c_teal, "lw": 0.9, "alpha": 0.95},
        )
    ax.set_title(r"B. One-Sided Magnitude Spectrum $\frac{2}{N}|F(f)|$ ($0 - 0.22\ \mathrm{hr}^{-1}$)")
    ax.set_xlabel(r"Frequency $f$ (cycles / hour)")
    ax.set_ylabel("Amplitude (thousands of players)")
    ax.set_xlim(0, 0.22)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#D8DCE2", fontsize=8.5)

    # --- Panel C: Zoomed 7-Day Window (Raw vs Top-K95 vs Low-Pass) ---
    ax = axes[1, 0]
    ts_z = timestamps[-168:]
    ax.plot(ts_z, p_m[-168:], color=c_gray, lw=1.5, alpha=0.80, label="Raw hourly players")
    ax.plot(
        ts_z,
        rk_m[-168:],
        color=c_teal,
        lw=2.0,
        ls="-",
        label=f"Top-K (K={k95} pairs, ≥95% energy)",
    )
    ax.plot(ts_z, lp_m[-168:], color=c_rose, lw=2.0, ls="--", label="Low-pass weekly/slow trend")

    is_wknd = np.array([dt.weekday() in (5, 6) for dt in ts_z], dtype=int)
    wknd_starts = np.where(np.diff(np.r_[0, is_wknd, 0]) == 1)[0]
    wknd_ends = np.where(np.diff(np.r_[0, is_wknd, 0]) == -1)[0] - 1
    for i, (s_i, e_i) in enumerate(zip(wknd_starts, wknd_ends)):
        ax.axvspan(
            ts_z[s_i],
            ts_z[e_i],
            color=c_cyan,
            alpha=0.14,
            label="Weekend (Sat–Sun UTC)" if i == 0 else None,
        )
    ax.set_title("C. Final 7-Day Zoom: Raw Data vs. Top-K Compression & Trend")
    ax.set_ylabel("Concurrent Players (millions)")
    ax.set_xlabel("Date (UTC)")
    ax.set_ylim(0.28, 1.54)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a\n%b %d"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.grid(True)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, edgecolor="#D8DCE2", fontsize=8.2)

    # --- Panel D: Top-K Parseval Energy Retention & RMSE Trade-Off ---
    ax = axes[1, 1]
    k_vals = np.array([r["k_pairs"] for r in sweep_rows])
    energy_pct = np.array([r["energy_pct"] for r in sweep_rows])
    rmse_k = np.array([r["rmse"] for r in sweep_rows]) / 1e3

    l1 = ax.plot(k_vals, energy_pct, color=c_indigo, lw=2.2, marker="o", ms=4.2, label=r"Parseval Energy $E_K$ (= $R^2$, %)")
    ax.axhline(90.0, color="#999999", ls=":", lw=1.1)
    ax.axhline(95.0, color=c_teal, ls=":", lw=1.1)
    ax.axvline(k90, color="#999999", ls="--", lw=1.0, alpha=0.85)
    ax.axvline(k95, color=c_teal, ls="--", lw=1.1, alpha=0.85)

    e90_val = next(r["energy_pct"] for r in sweep_rows if r["k_pairs"] == k90)
    e95_val = next(r["energy_pct"] for r in sweep_rows if r["k_pairs"] == k95)
    ax.annotate(
        f"K={k90} ({e90_val:.1f}%)",
        xy=(k90, e90_val),
        xytext=(k90 + 1.8, max(78.0, e90_val - 7.5)),
        fontsize=8.5,
        fontweight="bold",
        color=c_gray,
        arrowprops={"arrowstyle": "->", "color": c_gray, "lw": 1.0},
    )
    ax.annotate(
        f"K={k95} ({e95_val:.1f}%)",
        xy=(k95, e95_val),
        xytext=(k95 + 2.0, min(97.5, e95_val - 4.8)),
        fontsize=8.5,
        fontweight="bold",
        color=c_teal,
        arrowprops={"arrowstyle": "->", "color": c_teal, "lw": 1.0},
    )

    ax.set_title("D. Top-K Compression: Energy Retention vs. Reconstruction RMSE")
    ax.set_xlabel("Retained Positive-Frequency Conjugate Pairs K (plus DC mean)")
    ax.set_ylabel("Spectral Energy Retained (%)", color=c_indigo)
    ax.tick_params(axis="y", labelcolor=c_indigo)
    ax.set_ylim(55, 102)
    ax.set_xlim(0.5, float(k_vals.max()) + 0.5)
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_linewidth(0.8)
    l2 = ax2.plot(k_vals, rmse_k, color=c_rose, lw=2.0, ls="--", marker="s", ms=3.8, label="RMSE (thousands of players)")
    ax2.set_ylabel("Reconstruction RMSE (thousands)", color=c_wine)
    ax2.tick_params(axis="y", labelcolor=c_wine)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax.legend(lines, labels, loc="center right", frameon=True, framealpha=0.95, edgecolor="#D8DCE2", fontsize=8.4)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    pdf_path = FIG_DIR / "fig1_cs2_fourier_analysis.pdf"
    png_path = FIG_DIR / "fig1_cs2_fourier_analysis.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"\nExported Figure 1 -> {pdf_path.relative_to(ROOT_DIR)} & {png_path.relative_to(ROOT_DIR)}")


def main() -> None:
    timestamps, p, anomaly_mask = load_cs2_hourly(DATA_DIR / "cs2_hourly_clean.csv")
    n = len(p)
    mean_p = float(np.mean(p))
    x_centered = p - mean_p

    # --- 1. Discrete Fourier Transform ---
    spec = compute_rfft_spectrum(x_centered, dt=DT_HOURS)
    total_ac_energy = float(np.sum(spec["energy_weights"][1:]))

    # Numerical verification of Parseval's Theorem
    time_energy = float(np.sum(x_centered ** 2))
    parseval_rel_err = abs(time_energy - spec["total_energy"]) / time_energy

    print("=" * 78)
    print("ANALYSIS 1: FOURIER SPECTRAL ANALYSIS — COUNTER-STRIKE 2 (HOURLY, N = 672)")
    print("=" * 78)
    print(f"Date range (UTC): {timestamps[0].isoformat()} -> {timestamps[-1].isoformat()}")
    print(
        f"Mean={mean_p:,.1f} | Std={np.std(p):,.1f} | "
        f"Min={np.min(p):,.0f} | Max={np.max(p):,.0f} | Range={np.ptp(p):,.0f}"
    )
    print(f"Sampling dt = {DT_HOURS:.1f} hr | Nyquist f_Nyq = {0.5/DT_HOURS:.2f} hr^-1 | df = {1/(n*DT_HOURS):.6f} hr^-1")
    print(f"Parseval energy check relative error: {parseval_rel_err:.2e}")

    # Top 10 dominant positive-frequency conjugate pairs
    pos_ranked = np.argsort(spec["energy_weights"][1:])[::-1] + 1
    print("\nTop 10 Dominant Positive-Frequency Conjugate Pairs (ranked by Parseval energy):")
    print(f"{'Rank':>4} | {'Bin k':>5} | {'Freq (1/hr)':>11} | {'Period (hr)':>11} | {'Amp (players)':>14} | {'Energy %':>9} | {'Cumul %':>8}")
    print("-" * 78)
    top_modes = []
    cumul = 0.0
    for rank, k_bin in enumerate(pos_ranked[:10], start=1):
        fk = float(spec["freqs"][k_bin])
        period = 1.0 / fk
        amp = float(spec["amplitudes"][k_bin])
        epct = float(spec["energy_weights"][k_bin] / total_ac_energy * 100.0)
        cumul += epct
        print(f"{rank:4d} | {int(k_bin):5d} | {fk:11.6f} | {period:11.2f} | {amp:14,.1f} | {epct:8.2f}% | {cumul:7.2f}%")
        top_modes.append(
            {
                "rank": rank,
                "bin_k": int(k_bin),
                "freq_per_hr": round(fk, 6),
                "period_hr": round(period, 3),
                "amplitude_players": round(amp, 1),
                "energy_pct": round(epct, 3),
                "cumul_energy_pct": round(cumul, 3),
            }
        )

    # --- 2. Low-Pass Filtering at f_c = 1/48 hr^-1 ---
    lp_signal = lowpass_filter(spec["coeffs"], spec["freqs"], LOWPASS_CUTOFF_FREQ, n, mean_p)
    high_freq_signal = p - lp_signal
    lp_energy_pct = float(np.sum((lp_signal - mean_p) ** 2) / time_energy * 100.0)
    hf_energy_pct = float(np.sum(high_freq_signal ** 2) / time_energy * 100.0)
    print("\n--- Low-Pass Filter Decomposition (f_c = 1/48 hr^-1, bins k <= 14) ---")
    print(f"  Low-frequency band (trend + weekly, T > 48h): {lp_energy_pct:.2f}% of total variance")
    print(f"  High-frequency band (daily + harmonics + noise, T <= 48h): {hf_energy_pct:.2f}% of total variance")
    print(f"  Low-pass trend range: min={lp_signal.min():,.0f}, max={lp_signal.max():,.0f} (peak-to-trough={np.ptp(lp_signal):,.0f})")

    # --- 3. Top-K Fourier Compression (K = retained positive-frequency conjugate pairs) ---
    print("\n--- Top-K Fourier Compression (K = Positive-Frequency Conjugate Pairs + DC Mean) ---")
    sweep_rows = []
    for k_val in range(1, 26):
        recon, _, eratio = top_k_reconstruct(spec["coeffs"], spec["energy_weights"], k_val, n, mean_p)
        m = compute_fit_metrics(p, recon)
        comp_ratio = (1.0 - (2 * k_val + 1) / n) * 100.0
        sweep_rows.append(
            {
                "k_pairs": k_val,
                "real_params": 2 * k_val + 1,
                "compression_pct": round(comp_ratio, 2),
                "energy_pct": round(eratio * 100.0, 3),
                "r2": round(m["r2"], 5),
                "rmse": round(m["rmse"], 1),
                "mae": round(m["mae"], 1),
                "mape_pct": round(m["mape_pct"], 2),
            }
        )

    k90 = next(r["k_pairs"] for r in sweep_rows if r["energy_pct"] >= 90.0)
    k95 = next(r["k_pairs"] for r in sweep_rows if r["energy_pct"] >= 95.0)
    report_ks = sorted(set([1, 2, 3, 5, k90, 10, k95, 20]))
    print(f"{'K pairs':>7} | {'Params (2K+1)':>13} | {'Comp %':>7} | {'Energy %':>9} | {'R^2':>8} | {'RMSE':>10} | {'MAPE %':>7}")
    print("-" * 76)
    for row in sweep_rows:
        if row["k_pairs"] in report_ks:
            print(
                f"{row['k_pairs']:7d} | {row['real_params']:13d} | "
                f"{row['compression_pct']:6.2f}% | {row['energy_pct']:8.2f}% | "
                f"{row['r2']:8.5f} | {row['rmse']:10,.1f} | {row['mape_pct']:6.2f}%"
            )
    print(f"  Smallest K reaching >=90% energy: K = {k90} pairs ({2*k90+1} real params / {n} samples)")
    print(f"  Smallest K reaching >=95% energy: K = {k95} pairs ({2*k95+1} real params / {n} samples)")

    # --- 4. Sensitivity Checks ---
    sens = run_sensitivity_checks(p, anomaly_mask, k90, k95)
    print("\n--- Sensitivity & Robustness Checks ---")
    print(f"  Hann-windowed top-5 periods (hr):      {sens['hann_top5_periods_hr']} (bins {sens['hann_top5_bins']})")
    print(f"  Linearly detrended top-5 periods (hr): {sens['detrended_top5_periods_hr']} (bins {sens['detrended_top5_bins']})")
    print(f"  4-week linear drift slope:             {sens['linear_trend_slope_players_per_day']:+,.1f} players/day")
    print(f"  Weekly (k=4) energy after detrending:  {sens['detrended_weekly_bin4_energy_pct']:.2f}%")
    if sens["anomaly_count"] > 0:
        print(
            f"  After interpolating {sens['anomaly_count']} anomaly dips: "
            f"E(K={k90})={sens['energy_at_k90_without_anomalies_pct']}%, "
            f"E(K={k95})={sens['energy_at_k95_without_anomalies_pct']}%"
        )

    # Generate Figure 1
    recon_k95, _, _ = top_k_reconstruct(spec["coeffs"], spec["energy_weights"], k95, n, mean_p)
    make_figure_1(timestamps, p, anomaly_mask, spec, lp_signal, recon_k95, k90, k95, sweep_rows)

    summary = {
        "n_hours": n,
        "start_utc": timestamps[0].isoformat(),
        "end_utc": timestamps[-1].isoformat(),
        "mean_players": round(mean_p, 1),
        "std_players": round(float(np.std(p)), 1),
        "min_players": round(float(np.min(p)), 1),
        "max_players": round(float(np.max(p)), 1),
        "parseval_rel_err": parseval_rel_err,
        "top_10_modes": top_modes,
        "lowpass_cutoff_per_hr": LOWPASS_CUTOFF_FREQ,
        "lowpass_variance_pct": round(lp_energy_pct, 2),
        "highpass_variance_pct": round(hf_energy_pct, 2),
        "k90_pairs": k90,
        "k95_pairs": k95,
        "k_compression_table": [r for r in sweep_rows if r["k_pairs"] in report_ks],
        "sensitivity": sens,
        "figure_pdf": "figures/fig1_cs2_fourier_analysis.pdf",
        "figure_png": "figures/fig1_cs2_fourier_analysis.png",
    }
    out_json = DATA_DIR / "results_fourier.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Fourier results summary -> {out_json.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
