"""
analysis_ode.py
---------------
Analysis 2: First-Order Linear / Separable ODE Modeling of Post-Launch Player Decay
for Elden Ring monthly peak concurrent players (Mar 2022 – Sep 2026).

Mathematical Methods:
  - First-Order Differential Equations:
      * Governing IVP (Autonomous, Separable, and First-Order Linear):
            dP/dt = -k * (P - P_eq),   P(0) = P_0
            <=>  P' + k*P = k*P_eq
      * Picard's Existence & Uniqueness Theorem:
            f(t, P) = -k*(P - P_eq) and df/dP = -k are continuous on R^2,
            guaranteeing a unique global solution through (0, P_0).
      * Analytical Solution via Integrating Factor r(t) = exp(int k dt) = exp(k*t):
            d/dt [e^(k*t) * P(t)] = k * P_eq * e^(k*t)
            ==> P(t) = P_eq + (P_0 - P_eq) * exp(-k*t)
      * Qualitative Analysis:
            Slope field in (t, P) space; unique equilibrium P* = P_eq is a
            stable equilibrium since df/dP = -k < 0.
            Decay half-life: t_{1/2} = ln(2) / k.

Implementation Note:
  Parameter estimation uses an exact, transparent Levenberg-Marquardt nonlinear
  least-squares solver written in pure NumPy with analytical Jacobian derivatives
  and Gauss-Newton covariance s^2 * (J^T J)^(-1), requiring zero opaque wrappers.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
FIG_DIR = ROOT_DIR / "figures"


def load_elden_ring_monthly(csv_path: Path) -> list[dict]:
    """Load preprocessed Elden Ring monthly dataset from CSV."""
    rows: list[dict] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "timestamp_utc": datetime.fromisoformat(row["timestamp_utc"]),
                    "year_month": row["year_month"],
                    "days_since_peak": float(row["days_since_peak"]),
                    "t_months": float(row["t_months"]),
                    "players": float(row["players"]),
                    "phase": row["phase"],
                }
            )
    return rows


def ode_solution(t: np.ndarray, k: float, p_eq: float, p0: float) -> np.ndarray:
    """
    Exact analytical solution to the first-order linear IVP:
        dP/dt = -k*(P - P_eq),  P(0) = P_0
        ==> P(t) = P_eq + (P_0 - P_eq) * exp(-k*t)
    """
    return p_eq + (p0 - p_eq) * np.exp(-k * t)


def levenberg_marquardt(
    residual_and_jac: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    theta0: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    max_iter: int = 500,
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Transparent Levenberg-Marquardt nonlinear least-squares optimizer.
    Minimizes sum_i r_i(theta)^2 subject to box bounds [lower, upper], and returns
    (theta_hat, covariance_matrix) where Cov = s^2 * (J^T J)^(-1), s^2 = RSS/(n-p).
    """
    theta = np.clip(theta0.astype(np.float64), lower, upper)
    lam = 1e-3
    r, J = residual_and_jac(theta)
    cost = 0.5 * float(np.dot(r, r))

    for _ in range(max_iter):
        jtj = J.T @ J
        jtr = J.T @ r
        diag_scale = np.maximum(np.diag(jtj), 1e-12)
        step = -np.linalg.solve(jtj + lam * np.diag(diag_scale), jtr)
        cand = np.clip(theta + step, lower, upper)
        r_cand, J_cand = residual_and_jac(cand)
        cost_cand = 0.5 * float(np.dot(r_cand, r_cand))

        if cost_cand < cost:
            rel_improve = abs(cost - cost_cand) / max(cost, 1e-18)
            theta, r, J, cost = cand, r_cand, J_cand, cost_cand
            lam = max(lam * 0.3, 1e-12)
            if rel_improve < tol and float(np.linalg.norm(step)) < tol:
                break
        else:
            lam *= 5.0
            if lam > 1e14:
                break

    # Gauss-Newton parameter covariance matrix: Cov = (RSS / dof) * (J^T J)^(-1)
    n_obs = len(r)
    n_params = len(theta)
    dof = max(n_obs - n_params, 1)
    rss = float(np.dot(r, r))
    s2 = rss / dof
    cov = s2 * np.linalg.inv(J.T @ J)
    return theta, cov


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute R^2, RMSE, MAE, MAPE (%), and max absolute residual."""
    resid = y_true - y_pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    mae = float(np.mean(np.abs(resid)))
    mape = float(np.mean(np.abs(resid / y_true)) * 100.0)
    max_abs = float(np.max(np.abs(resid)))
    return {
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "mape_pct": mape,
        "max_abs_resid": max_abs,
    }


def fit_unweighted_ivp(t: np.ndarray, y: np.ndarray, p0: float) -> dict:
    """
    Primary IVP estimation: unweighted nonlinear least squares minimizing
    sum_i (P(t_i; k, P_eq) - P_obs(t_i))^2 with P(0) anchored at P_0.
    """
    def res_and_jac(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k, peq = theta[0], theta[1]
        exp_kt = np.exp(-k * t)
        pred = peq + (p0 - peq) * exp_kt
        r = pred - y
        # Analytical Jacobian columns: dP/dk and dP/dP_eq
        d_dk = -(p0 - peq) * t * exp_kt
        d_dpeq = 1.0 - exp_kt
        return r, np.column_stack([d_dk, d_dpeq])

    popt, pcov = levenberg_marquardt(
        res_and_jac,
        theta0=np.array([0.75, 35_000.0]),
        lower=np.array([1e-4, 0.0]),
        upper=np.array([10.0, p0]),
    )
    k_hat, peq_hat = float(popt[0]), float(popt[1])
    se_k, se_peq = float(np.sqrt(pcov[0, 0])), float(np.sqrt(pcov[1, 1]))
    t_half = float(np.log(2.0) / k_hat)
    se_t_half = float((np.log(2.0) / (k_hat ** 2)) * se_k)

    y_hat = ode_solution(t, k_hat, peq_hat, p0)
    return {
        "k": k_hat,
        "se_k": se_k,
        "p_eq": peq_hat,
        "se_p_eq": se_peq,
        "p0": float(p0),
        "half_life_months": t_half,
        "se_half_life_months": se_t_half,
        "metrics": compute_metrics(y, y_hat),
        "y_pred": y_hat,
    }


def fit_logspace_ivp(t: np.ndarray, y: np.ndarray, p0: float) -> dict:
    """
    Sensitivity check 1 — Log-space / Relative-error fit:
    Minimizes sum_i [ln(P(t_i; k, P_eq)) - ln(P_obs(t_i))]^2.
    Weights percentage errors equally across both the launch peak (~952k) and
    the lower retention tail (~36k–52k).
    """
    log_y = np.log(y)

    def res_and_jac(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k, peq = theta[0], theta[1]
        exp_kt = np.exp(-k * t)
        pred = peq + (p0 - peq) * exp_kt
        r = np.log(pred) - log_y
        # Chain rule: d(ln P)/dtheta = (1/P) * dP/dtheta
        d_dk = (-(p0 - peq) * t * exp_kt) / pred
        d_dpeq = (1.0 - exp_kt) / pred
        return r, np.column_stack([d_dk, d_dpeq])

    popt, pcov = levenberg_marquardt(
        res_and_jac,
        theta0=np.array([0.80, 35_000.0]),
        lower=np.array([1e-4, 1.0]),
        upper=np.array([10.0, p0]),
    )
    k_hat, peq_hat = float(popt[0]), float(popt[1])
    se_k, se_peq = float(np.sqrt(pcov[0, 0])), float(np.sqrt(pcov[1, 1]))
    t_half = float(np.log(2.0) / k_hat)
    se_t_half = float((np.log(2.0) / (k_hat ** 2)) * se_k)

    y_hat = ode_solution(t, k_hat, peq_hat, p0)
    log_rmse = float(np.sqrt(np.mean((log_y - np.log(y_hat)) ** 2)))
    return {
        "k": k_hat,
        "se_k": se_k,
        "p_eq": peq_hat,
        "se_p_eq": se_peq,
        "p0": float(p0),
        "half_life_months": t_half,
        "se_half_life_months": se_t_half,
        "log_rmse": log_rmse,
        "metrics": compute_metrics(y, y_hat),
        "y_pred": y_hat,
    }


def fit_free_p0_unweighted(t: np.ndarray, y: np.ndarray, k_init: float, peq_init: float, p0_init: float) -> dict:
    """Sensitivity check 3 — Allow initial condition P_0 to vary freely."""
    def res_and_jac(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k, peq, p0 = theta[0], theta[1], theta[2]
        exp_kt = np.exp(-k * t)
        pred = peq + (p0 - peq) * exp_kt
        r = pred - y
        d_dk = -(p0 - peq) * t * exp_kt
        d_dpeq = 1.0 - exp_kt
        d_dp0 = exp_kt
        return r, np.column_stack([d_dk, d_dpeq, d_dp0])

    popt, _ = levenberg_marquardt(
        res_and_jac,
        theta0=np.array([k_init, peq_init, p0_init]),
        lower=np.array([1e-4, 0.0, 500_000.0]),
        upper=np.array([10.0, p0_init, 1_500_000.0]),
    )
    k_hat, peq_hat, p0_hat = float(popt[0]), float(popt[1]), float(popt[2])
    y_hat = ode_solution(t, k_hat, peq_hat, p0_hat)
    return {
        "k": k_hat,
        "half_life_months": float(np.log(2.0) / k_hat),
        "p_eq": peq_hat,
        "p0_free": p0_hat,
        "metrics": compute_metrics(y, y_hat),
    }


def make_figure_2(
    all_rows: list[dict],
    fit_rows: list[dict],
    unw: dict,
    logfit: dict,
    oos_stats: dict,
) -> None:
    """
    Generate publication-quality 3-panel figure exported as PDF + PNG:
      Panel A (Top-Left): Slope field of dP/dt = -k*(P - P_eq) + fitted ODE curves (Mar-Nov 2022)
      Panel B (Top-Right): Log-scale tail check comparing unweighted vs. relative-error fits
      Panel C (Bottom Full-Width): Full 2022-2026 out-of-sample evaluation & exogenous DLC shocks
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
    c_indigo = "#332288"   # Primary unweighted ODE model
    c_teal = "#44AA99"     # Secondary log-space sensitivity ODE
    c_rose = "#CC6677"     # Observed markers & equilibrium line
    c_wine = "#882255"     # Exogenous shock markers & out-of-sample median
    c_gray = "#666666"     # Neutral observed out-of-sample series
    c_arrows = "#B8B8B8"   # Slope-field arrows
    c_cyan = "#88CCEE"     # Subtle organic fit-window shading

    fig = plt.figure(figsize=(14.0, 9.6), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.35, wspace=0.24)
    fig.suptitle(
        "Analysis 2: First-Order Linear ODE Post-Launch Decay & Out-of-Sample Dynamics (Elden Ring)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
        color="#1A1A1A",
    )

    t_fit = np.array([r["t_months"] for r in fit_rows], dtype=np.float64)
    p_fit = np.array([r["players"] for r in fit_rows], dtype=np.float64)
    t_dense = np.linspace(0.0, float(t_fit.max()) + 0.3, 300)
    p_unw_dense = ode_solution(t_dense, unw["k"], unw["p_eq"], unw["p0"])
    p_log_dense = ode_solution(t_dense, logfit["k"], logfit["p_eq"], logfit["p0"])

    # --- Panel A: Slope Field & Post-Launch ODE Fit (Mar–Nov 2022) ---
    ax = fig.add_subplot(gs[0, 0])

    # Normalized direction field for dP/dt = -k*(P - P_eq) (slope field)
    t_grid = np.linspace(0.15, 8.15, 16)
    p_grid = np.linspace(0.0, 1.02, 13)  # millions
    TT, PP = np.meshgrid(t_grid, p_grid)
    dP_dt_m = -unw["k"] * (PP - unw["p_eq"] / 1e6)
    aspect_scale = 8.4 / 1.06
    U = np.ones_like(TT)
    V = dP_dt_m * aspect_scale
    norm = np.hypot(U, V)
    U_n = U / norm
    V_n = (V / norm) / aspect_scale
    ax.quiver(
        TT,
        PP,
        U_n,
        V_n,
        color=c_arrows,
        alpha=0.72,
        angles="xy",
        scale_units="xy",
        scale=2.6,
        width=0.0032,
        headwidth=3.2,
        headlength=3.8,
        zorder=1,
    )

    ax.plot(
        t_dense,
        p_unw_dense / 1e6,
        color=c_indigo,
        lw=2.4,
        zorder=3,
        label=rf"Unweighted ODE ($k={unw['k']:.3f}\ \mathrm{{mo}}^{{-1}},\ P_{{\mathrm{{eq}}}}={unw['p_eq']/1e3:.1f}\mathrm{{k}}$)",
    )
    ax.plot(
        t_dense,
        p_log_dense / 1e6,
        color=c_teal,
        lw=2.0,
        ls="--",
        zorder=3,
        label=rf"Log-space ODE ($k={logfit['k']:.3f}\ \mathrm{{mo}}^{{-1}},\ P_{{\mathrm{{eq}}}}={logfit['p_eq']/1e3:.1f}\mathrm{{k}}$)",
    )
    ax.axhline(
        unw["p_eq"] / 1e6,
        color=c_rose,
        ls=":",
        lw=1.6,
        zorder=2,
        label=rf"Stable equilibrium $P^* = P_{{\mathrm{{eq}}}} = {unw['p_eq']/1e3:.1f}\mathrm{{k}}$",
    )
    ax.scatter(
        t_fit,
        p_fit / 1e6,
        color=c_rose,
        edgecolor="white",
        s=62,
        lw=0.8,
        zorder=5,
        label="Observed monthly peak (Mar–Nov 2022)",
    )

    # Annotate Hype Half-Life t_{1/2}
    p_half = (unw["p_eq"] + 0.5 * (unw["p0"] - unw["p_eq"])) / 1e6
    ax.scatter([unw["half_life_months"]], [p_half], color=c_indigo, marker="D", s=44, zorder=6)
    ax.annotate(
        rf"Hype half-life $t_{{1/2}} = {unw['half_life_months']:.2f}$ mo"
        + f"\n({unw['half_life_months']*30.4375:.1f} days)",
        xy=(unw["half_life_months"], p_half),
        xytext=(2.35, 0.52),
        fontsize=8.7,
        fontweight="bold",
        color=c_indigo,
        arrowprops={"arrowstyle": "->", "color": c_indigo, "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": c_indigo, "lw": 0.9, "alpha": 0.95},
    )

    ax.set_title(r"A. Slope Field & IVP Solution: $\frac{dP}{dt} = -k(P - P_{\mathrm{eq}})$")
    ax.set_xlabel("Exact Elapsed Time Since Mar 2022 Peak (fractional months)")
    ax.set_ylabel("Monthly Peak Concurrent Players (millions)")
    ax.set_xlim(-0.2, 8.4)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#D8DCE2", fontsize=8.0)

    # --- Panel B: Log-Scale Tail Check (Unweighted vs. Log-Space Fit) ---
    ax = fig.add_subplot(gs[0, 1])
    ax.semilogy(
        t_dense,
        p_unw_dense,
        color=c_indigo,
        lw=2.3,
        label=f"Unweighted fit ($R^2={unw['metrics']['r2']:.4f}$, MAPE={unw['metrics']['mape_pct']:.1f}%)",
    )
    ax.semilogy(
        t_dense,
        p_log_dense,
        color=c_teal,
        lw=2.0,
        ls="--",
        label=f"Log-space fit ($R^2={logfit['metrics']['r2']:.4f}$, MAPE={logfit['metrics']['mape_pct']:.1f}%)",
    )
    ax.axhline(unw["p_eq"], color=c_indigo, ls=":", lw=1.2, alpha=0.75)
    ax.axhline(logfit["p_eq"], color=c_teal, ls=":", lw=1.2, alpha=0.85)
    ax.scatter(t_fit, p_fit, color=c_rose, edgecolor="white", s=64, lw=0.8, zorder=5, label="Observed monthly peak")

    ax.annotate(
        f"Log-space floor: {logfit['p_eq']/1e3:.1f}k\nUnweighted floor: {unw['p_eq']/1e3:.1f}k",
        xy=(7.4, logfit["p_eq"]),
        xytext=(3.2, 23_500),
        fontsize=8.6,
        color="#1A1A1A",
        arrowprops={"arrowstyle": "->", "color": c_teal, "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#999999", "lw": 0.9, "alpha": 0.95},
    )

    ax.set_title("B. Log-Scale Tail Check: Unweighted vs. Relative-Error Sensitivity")
    ax.set_xlabel("Exact Elapsed Time Since Mar 2022 Peak (fractional months)")
    ax.set_ylabel("Monthly Peak Concurrent Players (log scale)")
    ax.set_xlim(-0.2, 8.4)
    ax.set_ylim(18_000, 1_350_000)
    ax.grid(True, which="both", alpha=0.20)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#D8DCE2", fontsize=8.3)

    # --- Panel C: Full 2022–2026 Out-of-Sample Evaluation & Exogenous Shocks ---
    ax = fig.add_subplot(gs[1, :])
    post_rows = [r for r in all_rows if r["t_months"] >= 0.0]
    ts_all = [r["timestamp_utc"] for r in post_rows]
    t_all = np.array([r["t_months"] for r in post_rows], dtype=np.float64)
    p_all_k = np.array([r["players"] for r in post_rows], dtype=np.float64) / 1e3
    ode_unw_all_k = ode_solution(t_all, unw["k"], unw["p_eq"], unw["p0"]) / 1e3
    ode_log_all_k = ode_solution(t_all, logfit["k"], logfit["p_eq"], logfit["p0"]) / 1e3

    ax.axvspan(
        fit_rows[0]["timestamp_utc"],
        fit_rows[-1]["timestamp_utc"],
        color=c_cyan,
        alpha=0.14,
        label="Organic fit window (Mar–Nov 2022, n = 9)",
    )
    ax.plot(ts_all, p_all_k, color=c_gray, lw=1.55, marker="o", ms=3.4, alpha=0.88, label="Observed monthly peak (2022–2026)")
    ax.plot(ts_all, ode_unw_all_k, color=c_indigo, lw=2.2, label=f"Extrapolated ODE (Unweighted $P_{{eq}}={unw['p_eq']/1e3:.1f}$k)")
    ax.plot(ts_all, ode_log_all_k, color=c_teal, lw=1.8, ls="--", label=f"Extrapolated ODE (Log-space $P_{{eq}}={logfit['p_eq']/1e3:.1f}$k)")
    ax.axhline(
        oos_stats["quiet_median_players"] / 1e3,
        color=c_wine,
        ls="-.",
        lw=1.35,
        alpha=0.80,
        label=f"Out-of-sample non-shock median ({oos_stats['quiet_median_players']/1e3:.1f}k players)",
    )

    shock_labels = [
        ("2022-12", "Colosseum PvP +\nWinter Sale (Dec 2022)", (26, 62)),
        ("2024-06", "Shadow of the Erdtree\nDLC Launch (Jun 2024)", (-165, -24)),
    ]
    for ym, label_txt, offset_pts in shock_labels:
        matches = [r for r in post_rows if r["year_month"] == ym]
        if len(matches) == 1:
            r = matches[0]
            ax.scatter([r["timestamp_utc"]], [r["players"] / 1e3], color=c_wine, edgecolor="white", lw=0.6, s=58, zorder=6)
            ax.annotate(
                f"{label_txt}\n({r['players']/1e3:.0f}k)",
                xy=(r["timestamp_utc"], r["players"] / 1e3),
                xytext=offset_pts,
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color="#1A1A1A",
                arrowprops={"arrowstyle": "->", "color": c_wine, "lw": 1.2},
                bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": c_wine, "lw": 0.9, "alpha": 0.95},
            )

    ax.set_title("C. Full 2022–2026 Out-of-Sample Evaluation: Autonomous Equilibrium vs. Exogenous Content Shocks")
    ax.set_xlabel("Date (UTC)")
    ax.set_ylabel("Monthly Peak Players (thousands)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.set_ylim(0, 1060)
    ax.grid(True)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, edgecolor="#D8DCE2", fontsize=8.2)

    pdf_path = FIG_DIR / "fig2_elden_ring_ode_decay.pdf"
    png_path = FIG_DIR / "fig2_elden_ring_ode_decay.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"\nExported Figure 2 -> {pdf_path.relative_to(ROOT_DIR)} & {png_path.relative_to(ROOT_DIR)}")


def main() -> None:
    all_rows = load_elden_ring_monthly(DATA_DIR / "elden_ring_monthly_clean.csv")
    fit_rows = [r for r in all_rows if r["phase"] == "fit_window"]
    oos_rows = [r for r in all_rows if r["phase"] == "out_of_sample"]

    t_fit = np.array([r["t_months"] for r in fit_rows], dtype=np.float64)
    p_fit = np.array([r["players"] for r in fit_rows], dtype=np.float64)
    p0 = float(p_fit[0])

    # --- 1. Primary Unweighted IVP Fit (Mar–Nov 2022, n = 9) ---
    unw = fit_unweighted_ivp(t_fit, p_fit, p0)

    # --- 2. Sensitivity Check 1: Log-Space / Relative-Error Fit ---
    logfit = fit_logspace_ivp(t_fit, p_fit, p0)

    # --- 3. Sensitivity Check 2: Log-Linearized OLS Check on ln(P - P_eq) ---
    # Check linearity using floor strictly below min(p_fit) (e.g. 90% of logfit P_eq if needed)
    peq_for_lin = min(unw["p_eq"], logfit["p_eq"], float(np.min(p_fit)) - 1.0)
    mask_pos = p_fit > peq_for_lin
    slope_ols, _ = np.polyfit(t_fit[mask_pos], np.log(p_fit[mask_pos] - peq_for_lin), 1)
    k_ols = float(-slope_ols)
    corr_ols = float(np.corrcoef(t_fit[mask_pos], np.log(p_fit[mask_pos] - peq_for_lin))[0, 1])

    # --- 4. Sensitivity Check 3: Free-P0 Unweighted Fit ---
    free_p0_res = fit_free_p0_unweighted(t_fit, p_fit, unw["k"], unw["p_eq"], p0)

    # --- 5. Sensitivity Check 4: Window-Length Stability (n = 7, 8, 9 months) ---
    window_checks = []
    for n_win in [7, 8, 9]:
        sub_u = fit_unweighted_ivp(t_fit[:n_win], p_fit[:n_win], p0)
        sub_l = fit_logspace_ivp(t_fit[:n_win], p_fit[:n_win], p0)
        window_checks.append(
            {
                "n_months": n_win,
                "end_month": fit_rows[n_win - 1]["year_month"],
                "unw_k": round(sub_u["k"], 4),
                "unw_half_life_mo": round(sub_u["half_life_months"], 3),
                "unw_p_eq": round(sub_u["p_eq"], 0),
                "log_k": round(sub_l["k"], 4),
                "log_half_life_mo": round(sub_l["half_life_months"], 3),
                "log_p_eq": round(sub_l["p_eq"], 0),
            }
        )

    # --- 6. Out-of-Sample Evaluation (2022-12 through 2026-09) ---
    t_oos = np.array([r["t_months"] for r in oos_rows], dtype=np.float64)
    p_oos = np.array([r["players"] for r in oos_rows], dtype=np.float64)
    pred_oos_unw = ode_solution(t_oos, unw["k"], unw["p_eq"], p0)
    pred_oos_log = ode_solution(t_oos, logfit["k"], logfit["p_eq"], p0)

    shock_threshold = 100_000.0
    shock_mask = p_oos >= shock_threshold
    quiet_mask = ~shock_mask

    shock_list = sorted(
        [
            {"year_month": oos_rows[i]["year_month"], "players": int(p_oos[i])}
            for i in range(len(oos_rows))
            if shock_mask[i]
        ],
        key=lambda d: d["players"],
        reverse=True,
    )

    oos_stats = {
        "n_oos_months": int(len(oos_rows)),
        "oos_start": oos_rows[0]["year_month"],
        "oos_end": oos_rows[-1]["year_month"],
        "all_oos_min": float(np.min(p_oos)),
        "all_oos_median": float(np.median(p_oos)),
        "all_oos_mean": float(np.mean(p_oos)),
        "all_oos_max": float(np.max(p_oos)),
        "all_oos_max_month": oos_rows[int(np.argmax(p_oos))]["year_month"],
        "shock_threshold_players": shock_threshold,
        "n_shock_months": int(shock_mask.sum()),
        "n_quiet_months": int(quiet_mask.sum()),
        "quiet_median_players": float(np.median(p_oos[quiet_mask])),
        "quiet_q25_players": float(np.percentile(p_oos[quiet_mask], 25)),
        "quiet_q75_players": float(np.percentile(p_oos[quiet_mask], 75)),
        "quiet_mean_players": float(np.mean(p_oos[quiet_mask])),
        "quiet_rmse_vs_unw": float(np.sqrt(np.mean((p_oos[quiet_mask] - pred_oos_unw[quiet_mask]) ** 2))),
        "quiet_mae_vs_unw": float(np.mean(np.abs(p_oos[quiet_mask] - pred_oos_unw[quiet_mask]))),
        "quiet_rmse_vs_log": float(np.sqrt(np.mean((p_oos[quiet_mask] - pred_oos_log[quiet_mask]) ** 2))),
        "quiet_mae_vs_log": float(np.mean(np.abs(p_oos[quiet_mask] - pred_oos_log[quiet_mask]))),
        "top_shock_months": shock_list[:8],
    }

    print("=" * 78)
    print("ANALYSIS 2: FIRST-ORDER LINEAR ODE DECAY — ELDEN RING (MONTHLY, 2022–2026)")
    print("=" * 78)
    print(f"IVP: dP/dt = -k*(P - P_eq), P(0) = {p0:,.0f} (Mar 2022 launch peak)")
    print(
        f"Fit window: {fit_rows[0]['year_month']} -> {fit_rows[-1]['year_month']} "
        f"(n = {len(fit_rows)} months, exact fractional months)"
    )

    print("\n--- Primary Fit (Unweighted Nonlinear Least Squares) ---")
    print(f"  k       = {unw['k']:.4f} +/- {unw['se_k']:.4f} month^-1")
    print(
        f"  t_{{1/2}} = {unw['half_life_months']:.3f} +/- {unw['se_half_life_months']:.3f} months "
        f"({unw['half_life_months']*30.4375:.1f} days)"
    )
    print(f"  P_eq    = {unw['p_eq']:,.0f} +/- {unw['se_p_eq']:,.0f} players")
    print(
        f"  Fit diagnostics: R^2 = {unw['metrics']['r2']:.5f} | RMSE = {unw['metrics']['rmse']:,.1f} | "
        f"MAE = {unw['metrics']['mae']:,.1f} | MAPE = {unw['metrics']['mape_pct']:.2f}%"
    )

    print("\n--- Sensitivity Check 1: Log-Space (Relative-Error) Fit ---")
    print(f"  k       = {logfit['k']:.4f} +/- {logfit['se_k']:.4f} month^-1")
    print(
        f"  t_{{1/2}} = {logfit['half_life_months']:.3f} +/- {logfit['se_half_life_months']:.3f} months "
        f"({logfit['half_life_months']*30.4375:.1f} days)"
    )
    print(f"  P_eq    = {logfit['p_eq']:,.0f} +/- {logfit['se_p_eq']:,.0f} players")
    print(
        f"  Fit diagnostics: R^2 = {logfit['metrics']['r2']:.5f} | RMSE = {logfit['metrics']['rmse']:,.1f} | "
        f"MAE = {logfit['metrics']['mae']:,.1f} | MAPE = {logfit['metrics']['mape_pct']:.2f}% | Log-RMSE = {logfit['log_rmse']:.4f}"
    )

    print("\n--- Fit-Window Point-by-Point Residuals ---")
    print(f"{'Month':>8} | {'t (mo)':>7} | {'Observed':>10} | {'Unw Pred':>10} | {'Unw Err%':>8} | {'Log Pred':>10} | {'Log Err%':>8}")
    print("-" * 78)
    for i, r in enumerate(fit_rows):
        obs = r["players"]
        pu = unw["y_pred"][i]
        pl = logfit["y_pred"][i]
        print(
            f"{r['year_month']:>8} | {r['t_months']:7.3f} | {obs:10,.0f} | "
            f"{pu:10,.0f} | {(pu-obs)/obs*100:+7.1f}% | {pl:10,.0f} | {(pl-obs)/obs*100:+7.1f}%"
        )

    print("\n--- Additional Sensitivity Checks ---")
    print(f"  Log-linearized OLS (P_eq={peq_for_lin:,.0f}): k = {k_ols:.4f} mo^-1, r^2 = {corr_ols**2:.5f}")
    print(
        f"  Free-P0 unweighted fit: P0 = {free_p0_res['p0_free']:,.0f}, k = {free_p0_res['k']:.4f} mo^-1, "
        f"t_{{1/2}} = {free_p0_res['half_life_months']:.3f} mo, P_eq = {free_p0_res['p_eq']:,.0f}, "
        f"R^2 = {free_p0_res['metrics']['r2']:.5f}"
    )
    print("  Window-length stability:")
    for wc in window_checks:
        print(
            f"    n={wc['n_months']} (through {wc['end_month']}): "
            f"Unw [k={wc['unw_k']:.4f}, t1/2={wc['unw_half_life_mo']:.3f}mo, Peq={wc['unw_p_eq']:,.0f}] | "
            f"Log [k={wc['log_k']:.4f}, t1/2={wc['log_half_life_mo']:.3f}mo, Peq={wc['log_p_eq']:,.0f}]"
        )

    print("\n--- Out-of-Sample Evaluation (2022-12 to 2026-09) ---")
    print(f"  Period: {oos_stats['oos_start']} -> {oos_stats['oos_end']} (n = {oos_stats['n_oos_months']} months)")
    print(
        f"  All OOS months: min={oos_stats['all_oos_min']:,.0f}, median={oos_stats['all_oos_median']:,.0f}, "
        f"mean={oos_stats['all_oos_mean']:,.0f}, max={oos_stats['all_oos_max']:,.0f} ({oos_stats['all_oos_max_month']})"
    )
    print(
        f"  Non-shock baseline months (<100k, n={oos_stats['n_quiet_months']}): "
        f"median={oos_stats['quiet_median_players']:,.0f} "
        f"(IQR: {oos_stats['quiet_q25_players']:,.0f}–{oos_stats['quiet_q75_players']:,.0f}), "
        f"mean={oos_stats['quiet_mean_players']:,.0f}"
    )
    print(
        f"  Baseline MAE vs. P_eq: Unweighted = {oos_stats['quiet_mae_vs_unw']:,.0f} players | "
        f"Log-space = {oos_stats['quiet_mae_vs_log']:,.0f} players"
    )
    print(f"  Exogenous shock months (>=100k, n={oos_stats['n_shock_months']}):")
    for sm in oos_stats["top_shock_months"]:
        print(f"    - {sm['year_month']}: {sm['players']:,} players")

    # Generate Figure 2
    make_figure_2(all_rows, fit_rows, unw, logfit, oos_stats)

    summary = {
        "fit_window_start": fit_rows[0]["year_month"],
        "fit_window_end": fit_rows[-1]["year_month"],
        "n_fit": int(len(fit_rows)),
        "p0_launch_peak": p0,
        "unweighted_fit": {k: v for k, v in unw.items() if k != "y_pred"},
        "logspace_fit": {k: v for k, v in logfit.items() if k != "y_pred"},
        "log_linearized_ols": {"peq_used": peq_for_lin, "k_ols": k_ols, "r2_linear": corr_ols ** 2},
        "free_p0_fit": free_p0_res,
        "window_stability": window_checks,
        "out_of_sample": oos_stats,
        "figure_pdf": "figures/fig2_elden_ring_ode_decay.pdf",
        "figure_png": "figures/fig2_elden_ring_ode_decay.png",
    }
    out_json = DATA_DIR / "results_ode.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved ODE results summary -> {out_json.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
