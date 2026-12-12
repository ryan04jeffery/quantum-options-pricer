"""
vol_calibration.py
================================================================
Volatility and parameter calibration from 65min SPX CSV data.

Outputs:
  sigma_adjusted  — EWMA vol × vol risk premium (use this in MC + BS)
  sigma_annual    — raw EWMA vol before premium
  lam             — MLE-optimised EWMA lambda
  p               — EWMA prob of up move        (for QAE circuit)
  u               — EWMA mean return | up        (for QAE circuit)
  d               — EWMA mean return | down      (for QAE circuit)
  sigma2_series   — full EWMA variance history   (for plotting)
================================================================
"""

import numpy as np
from scipy.optimize import minimize_scalar
import csv
import os
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
CSV_PATH         = "spx_65min.csv"
PERIODS_PER_DAY  = 7        # 7 x 65min candles per trading day
VOL_RISK_PREMIUM = 1.3      # implied vol / realised vol empirical ratio for SPX
                             # historically ~1.3x — closes gap between EWMA realised
                             # vol and market implied vol (variance risk premium)


# ─────────────────────────────────────────
# 1. LOAD CSV
# ─────────────────────────────────────────

def load_csv(path: str) -> np.ndarray:
    """Load close prices from CSV: YYYYMMDD, HH:MM, price — no header."""
    candidates = [
        path,
        os.path.join(os.path.dirname(os.path.abspath(__file__)), path),
    ]
    for p in candidates:
        if os.path.exists(p):
            closes = []
            with open(p, newline='') as f:
                for row in csv.reader(f):
                    closes.append(float(row[2]))
            closes = np.array(closes, dtype=float)
            return closes
    raise FileNotFoundError(
        f"CSV not found. Tried: {candidates}\n"
        f"Place '{path}' in the same folder as this script."
    )


# ─────────────────────────────────────────
# 2. EWMA VARIANCE SERIES
# ─────────────────────────────────────────

def ewma_variance_series(returns: np.ndarray, lam: float) -> np.ndarray:
    """
    Recursive EWMA variance:
        sigma2_t = lam * sigma2_{t-1} + (1 - lam) * r_{t-1}^2
    Seeded with full-sample variance.
    """
    n         = len(returns)
    sigma2    = np.empty(n)
    sigma2[0] = np.var(returns)
    for t in range(1, n):
        sigma2[t] = lam * sigma2[t - 1] + (1 - lam) * returns[t - 1] ** 2
    return sigma2


# ─────────────────────────────────────────
# 3. MLE OPTIMISATION OF LAMBDA
# ─────────────────────────────────────────

def optimise_lambda(returns: np.ndarray) -> float:
    """
    Find lambda that maximises the Gaussian log-likelihood of the
    EWMA variance model over the full return series.
    """
    def neg_ll(lam):
        if lam <= 0 or lam >= 1:
            return 1e10
        sigma2 = ewma_variance_series(returns, lam)
        s2 = sigma2[1:]
        r2 = returns[1:] ** 2
        if np.any(s2 <= 0):
            return 1e10
        return 0.5 * np.sum(np.log(s2) + r2 / s2)

    result = minimize_scalar(
        neg_ll,
        bounds=(0.80, 0.9999),
        method='bounded',
        options={'xatol': 1e-6},
    )
    return float(result.x)


# ─────────────────────────────────────────
# 4. CALIBRATE ALL PARAMETERS
# ─────────────────────────────────────────

def calibrate(returns: np.ndarray, lam: float) -> dict:
    """
    Calibrate sigma, p, u, d from return series using EWMA.

    sigma_annual    — annualised EWMA vol (realised, before premium)
    sigma_adjusted  — sigma_annual * VOL_RISK_PREMIUM  ← use this for pricing
    p               — EWMA prob of up move  (P measure, for QAE circuit)
    u               — EWMA mean return | up  (P measure, for QAE circuit)
    d               — EWMA mean return | down (P measure, for QAE circuit)

    p, u, d are real-world quantities and are NOT used in classical MC.
    They are reported here for direct use in the quantum circuit.
    """
    # ── Sigma ──────────────────────────────────────────────────────
    sigma2_series = ewma_variance_series(returns, lam)
    sigma2_now    = sigma2_series[-1]
    sigma_annual  = np.sqrt(sigma2_now * PERIODS_PER_DAY * 252)
    sigma_adjusted = sigma_annual * VOL_RISK_PREMIUM

    # ── p, u, d via EWMA recursive updates ─────────────────────────
    up_mask = returns > 0
    dn_mask = returns < 0

    p     = up_mask.mean()
    num_u = p * (returns[up_mask].mean() if up_mask.any() else 0.0)
    den_u = p
    num_d = (1 - p) * (returns[dn_mask].mean() if dn_mask.any() else 0.0)
    den_d = (1 - p)

    for r in returns:
        ind_up = 1.0 if r > 0 else 0.0
        ind_dn = 1.0 if r < 0 else 0.0
        p      = lam * p     + (1 - lam) * ind_up
        num_u  = lam * num_u + (1 - lam) * r * ind_up
        den_u  = lam * den_u + (1 - lam) * ind_up
        num_d  = lam * num_d + (1 - lam) * r * ind_dn
        den_d  = lam * den_d + (1 - lam) * ind_dn

    u = num_u / den_u if den_u > 1e-12 else 0.0
    d = num_d / den_d if den_d > 1e-12 else 0.0

    return {
        "sigma_annual":   sigma_annual,    # raw EWMA realised vol
        "sigma_adjusted": sigma_adjusted,  # vol risk premium applied — USE THIS
        "sigma2_now":     sigma2_now,
        "sigma2_series":  sigma2_series,
        "lam":            lam,
        "p":              p,
        "u":              u,
        "d":              d,
    }


# ─────────────────────────────────────────
# RUN STANDALONE
# ─────────────────────────────────────────

def run(verbose: bool = True) -> dict:
    """
    Load CSV, optimise lambda, calibrate all parameters.
    Returns the calibration dict. Call this from other scripts.
    """
    closes  = load_csv(CSV_PATH)
    returns = np.diff(np.log(closes))
    S0      = closes[-1]
    lam     = optimise_lambda(returns)
    calib   = calibrate(returns, lam)
    calib["S0"]      = S0
    calib["returns"] = returns

    if verbose:
        print("=" * 55)
        print(" Volatility Calibration — SPX 65min")
        print("=" * 55)
        print(f"  CSV              : {CSV_PATH}")
        print(f"  Closes loaded    : {len(closes)}")
        print(f"  Returns          : {len(returns)}")
        print(f"  S₀               = {S0:.2f}")
        print(f"\n  λ (MLE optimal)  = {lam:.6f}")
        print(f"  RiskMetrics ref  = {0.94**(1/PERIODS_PER_DAY):.6f}  (daily 0.94 scaled)")
        print(f"\n  σ EWMA realised  = {calib['sigma_annual']*100:.2f}%")
        print(f"  Vol risk premium = ×{VOL_RISK_PREMIUM}")
        print(f"  σ adjusted       = {calib['sigma_adjusted']*100:.2f}%  ← used for pricing")
        print(f"\n  -- QAE parameters (P measure) --")
        print(f"  p  (prob up)     = {calib['p']:.4f}  ({calib['p']*100:.1f}%)")
        print(f"  u  (mean up ret) = {calib['u']*100:.4f}% per 65min period")
        print(f"  d  (mean dn ret) = {calib['d']*100:.4f}% per 65min period")
        print("=" * 55)

    return calib


if __name__ == "__main__":
    run()
