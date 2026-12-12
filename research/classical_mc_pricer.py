"""
Classical Monte Carlo Option Pricer — SPX European Call/Put
================================================================
Data         : spx_65min.csv  (65min bars, ~507 trading days)
Vol          : imported from vol_calibration.py
Simulation   : Standard GBM under risk-neutral measure Q
               dS = r*S*dt + sigma*S*dW
               Drift = risk-free rate r
               Vol   = EWMA sigma (with vol risk premium) from vol_calibration.py
Benchmark    : Black-Scholes with same adjusted vol
================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')

from vol_calibration import run as calibrate_vol

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
STRIKE          = None      # None = nearest SPX strike (25pt increment)
T               = 21 / 252  # 1 month = 21 trading days
RISK_FREE_RATE  = 0.043     # annualised risk-free rate
N_SIMULATIONS   = 100_000   # MC paths
OPTION_TYPE     = "call"    # "call" or "put"
PERIODS_PER_DAY = 7         # 7 x 65min candles per trading day
N_STEPS         = max(1, int(round(T * 252 * PERIODS_PER_DAY)))  # 147 steps


# ─────────────────────────────────────────
# 1. SIMULATE PATHS — STANDARD GBM
# ─────────────────────────────────────────

def simulate_paths(
    S0: float,
    sigma_annual: float,
    r: float,
    T: float,
    n_steps: int,
    n_sims: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Risk-neutral GBM:
        log(S_{t+dt}/S_t) = (r - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z
    Z ~ N(0,1). Drift = r always.
    """
    dt    = T / n_steps
    drift = (r - 0.5 * sigma_annual ** 2) * dt
    vol   = sigma_annual * np.sqrt(dt)
    Z     = rng.standard_normal((n_steps, n_sims))
    log_S = np.full(n_sims, np.log(S0))
    for t in range(n_steps):
        log_S += drift + vol * Z[t]
    return np.exp(log_S)


# ─────────────────────────────────────────
# 2. PRICE OPTION
# ─────────────────────────────────────────

def price_option(
    S_T: np.ndarray,
    K: float,
    r: float,
    T: float,
    option_type: str,
) -> tuple[float, float, float]:
    """Discount average payoff. Returns (price, std_error, 95% CI half-width)."""
    payoffs  = np.maximum(S_T - K, 0) if option_type == "call" else np.maximum(K - S_T, 0)
    discount = np.exp(-r * T)
    price    = discount * np.mean(payoffs)
    std_err  = discount * np.std(payoffs) / np.sqrt(len(payoffs))
    ci_half  = 1.96 * std_err
    return price, std_err, ci_half


# ─────────────────────────────────────────
# 3. BLACK-SCHOLES BENCHMARK
# ─────────────────────────────────────────

def black_scholes(S0, K, r, T, sigma, option_type="call") -> float:
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)


# ─────────────────────────────────────────
# 4. CONVERGENCE ANALYSIS
# ─────────────────────────────────────────

def convergence_analysis(S0, sigma, r, T, n_steps, option_type, K, rng):
    ns     = [500, 1000, 2000, 5000, 10000, 25000, 50000, 100000]
    prices = []
    errors = []

    print(f"\n  {'N':>10}  {'Price':>10}  {'Std Err':>10}  {'95% CI':>24}")
    print("  " + "-" * 60)

    for n in ns:
        S_T       = simulate_paths(S0, sigma, r, T, n_steps, n, rng)
        p, se, ci = price_option(S_T, K, r, T, option_type)
        prices.append(p)
        errors.append(se)
        print(f"  {n:>10,}  {p:>10.4f}  {se:>10.6f}  [{p-ci:.4f}, {p+ci:.4f}]")

    return ns, prices, errors


# ─────────────────────────────────────────
# 5. PLOTS
# ─────────────────────────────────────────

def plot_results(S_T, S0, K, calib, ns, prices, errors,
                 option_price, ci_half, bs_price, option_type):

    sigma_adj = calib["sigma_adjusted"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"GBM Monte Carlo — SPX {option_type.capitalize()}  |  "
        f"K={K:.0f}  T={int(T*252)}d  "
        f"σ={calib['sigma_annual']*100:.1f}%×1.3={sigma_adj*100:.1f}%  "
        f"λ={calib['lam']:.4f}  N={N_SIMULATIONS:,}",
        fontsize=11, fontweight="bold",
    )

    # Plot 1: Terminal price distribution
    ax = axes[0, 0]
    ax.hist(S_T, bins=120, color="steelblue", edgecolor="none", alpha=0.8, density=True)
    ax.axvline(K,  color="red",    lw=1.5, linestyle="--", label=f"Strike K={K:.0f}")
    ax.axvline(S0, color="orange", lw=1.5, linestyle="--", label=f"S₀={S0:.0f}")
    ax.set_title("Terminal Price Distribution $S_T$")
    ax.set_xlabel("Index Level")
    ax.set_ylabel("Density")
    ax.legend()

    # Plot 2: EWMA vol history
    ax      = axes[0, 1]
    ann_vol = np.sqrt(calib["sigma2_series"] * PERIODS_PER_DAY * 252) * 100
    ax.plot(ann_vol, color="darkorange", lw=0.8, label="EWMA realised vol")
    ax.axhline(ann_vol.mean(), color="gray", lw=1, linestyle="--",
               label=f"Mean {ann_vol.mean():.1f}%")
    ax.axhline(calib["sigma_annual"] * 100, color="steelblue", lw=1.5, linestyle="--",
               label=f"Current realised {calib['sigma_annual']*100:.1f}%")
    ax.axhline(sigma_adj * 100, color="crimson", lw=1.5, linestyle="--",
               label=f"Adjusted {sigma_adj*100:.1f}% (×1.3)")
    ax.set_title(f"EWMA Volatility History  λ={calib['lam']:.4f}")
    ax.set_xlabel("65min Period")
    ax.set_ylabel("Volatility (%)")
    ax.legend(fontsize=8)

    # Plot 3: MC price convergence
    ax         = axes[1, 0]
    prices_arr = np.array(prices)
    errors_arr = np.array(errors)
    ax.plot(ns, prices_arr, "o-", color="steelblue", lw=2, label="MC Price")
    ax.fill_between(ns,
                    prices_arr - 1.96 * errors_arr,
                    prices_arr + 1.96 * errors_arr,
                    alpha=0.25, color="steelblue", label="95% CI")
    ax.axhline(option_price, color="green", lw=1.5, linestyle="--",
               label=f"MC Final {option_price:.2f}")
    ax.axhline(bs_price, color="red", lw=1.5, linestyle=":",
               label=f"BS {bs_price:.2f}")
    ax.set_xscale("log")
    ax.set_title("MC Convergence vs Number of Simulations")
    ax.set_xlabel("N (log scale)")
    ax.set_ylabel("Option Price")
    ax.legend()

    # Plot 4: Error scaling
    ax     = axes[1, 1]
    ns_arr = np.array(ns, dtype=float)
    ax.loglog(ns_arr, errors_arr, "o-", color="crimson", lw=2, label="Std Error")
    ref = errors_arr[0] * np.sqrt(ns_arr[0]) / np.sqrt(ns_arr)
    ax.loglog(ns_arr, ref, "--", color="gray", lw=1.5, label="1/√N reference")
    ax.set_title("Error Scaling (log-log)")
    ax.set_xlabel("N")
    ax.set_ylabel("Standard Error")
    ax.legend()

    plt.tight_layout()
    plt.savefig("mc_results.png", dpi=150, bbox_inches="tight")
    print("\n  Plot saved → mc_results.png")
    plt.show()


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

def main():
    print("=" * 60)
    print(" Classical MC Option Pricer — SPX")
    print("=" * 60)
    print(f"  T            : {int(T*252)} trading days ({N_STEPS} simulation steps)")
    print(f"  Simulations  : {N_SIMULATIONS:,}")

    rng = np.random.default_rng(42)

    # 1. Calibrate vol
    print(f"\n[1] Calibrating volatility...")
    calib = calibrate_vol(verbose=True)
    S0    = calib["S0"]
    sigma = calib["sigma_adjusted"]
    K     = STRIKE if STRIKE is not None else round(S0 / 25) * 25
    print(f"\n  Strike K = {K:.0f}  (nearest 25pt SPX strike to S₀={S0:.2f})")

    # 2. Simulate paths
    print(f"\n[2] Simulating {N_SIMULATIONS:,} paths ({N_STEPS} steps)...")
    S_T = simulate_paths(S0, sigma, RISK_FREE_RATE, T, N_STEPS, N_SIMULATIONS, rng)
    print(f"  E[S_T] = {np.mean(S_T):.2f}  (should be ≈ {S0 * np.exp(RISK_FREE_RATE * T):.2f})")

    # 3. Price option
    print(f"\n[3] Pricing {OPTION_TYPE} option...")
    price, std_err, ci_half = price_option(S_T, K, RISK_FREE_RATE, T, OPTION_TYPE)

    # 4. Black-Scholes benchmark
    bs_price = black_scholes(S0, K, RISK_FREE_RATE, T, sigma, OPTION_TYPE)

    print(f"\n  ┌────────────────────────────────────────────────┐")
    print(f"  │  MC Price      : {price:>10.4f}                   │")
    print(f"  │  95% CI        : [{price-ci_half:.4f}, {price+ci_half:.4f}]        │")
    print(f"  │  Std Error     : {std_err:>10.6f}                   │")
    print(f"  │  Black-Scholes : {bs_price:>10.4f}                   │")
    print(f"  │  Difference    : {abs(price-bs_price):>10.4f}                   │")
    print(f"  └────────────────────────────────────────────────┘")
    print(f"  In-the-money    : {np.mean(S_T > K)*100:.1f}%")

    # 5. Convergence
    print(f"\n[4] Running convergence analysis...")
    ns, conv_prices, conv_errors = convergence_analysis(
        S0, sigma, RISK_FREE_RATE, T, N_STEPS, OPTION_TYPE, K, rng
    )

    # 6. Plot
    print(f"\n[5] Generating plots...")
    plot_results(S_T, S0, K, calib, ns, conv_prices, conv_errors,
                 price, ci_half, bs_price, OPTION_TYPE)

    print("\nDone.")


if __name__ == "__main__":
    main()
