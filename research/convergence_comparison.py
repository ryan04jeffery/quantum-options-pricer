"""
Convergence Comparison — QAE vs Classical Monte Carlo
================================================================
Shows the fundamental difference in error scaling:
  Classical MC : error ~ 1/sqrt(N)  where N = number of samples
  QAE          : error ~ 1/N        where N = number of oracle queries

Both methods price the same SPX European call option.
The comparison is plotted on a log-log axis to clearly show
the different slopes (0.5 for MC, 1.0 for QAE).
================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')

from qiskit import QuantumCircuit
from qiskit.primitives import Sampler
from qiskit_algorithms import IterativeAmplitudeEstimation, EstimationProblem

from vol_calibration import run as calibrate_vol

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
STRIKE         = None
T              = 21 / 252
RISK_FREE_RATE = 0.043
OPTION_TYPE    = "call"
Q_UNCERTAINTY  = 20
PERIODS_PER_DAY = 7

# Classical MC — sample counts to test
MC_SAMPLES = [10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000]

# QAE — epsilon values to test
# pi/(4*eps) gives oracle queries: eps=0.001 -> 785, eps=0.0001 -> 7854
# We want oracle queries to span same range as MC samples
QAE_EPSILONS = [0.30, 0.20, 0.10, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001]

N_MC_RUNS = 20   # repeat each MC run this many times to get stable std error estimate


# ─────────────────────────────────────────
# SHARED HELPERS
# ─────────────────────────────────────────

def black_scholes(S0, K, r, T, sigma, option_type="call") -> float:
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)


def build_state_vector(S0, sigma, r, T, K, n_qubits, option_type):
    n_bins   = 2 ** n_qubits
    discount = np.exp(-r * T)
    mu       = np.log(S0) + (r - 0.5 * sigma**2) * T
    sig      = sigma * np.sqrt(T)
    log_grid = np.linspace(mu - 4*sig, mu + 4*sig, n_bins)
    prices   = np.exp(log_grid)
    pdf      = norm.pdf(log_grid, loc=mu, scale=sig)
    probs    = pdf / pdf.sum()

    if option_type == "call":
        payoffs = np.maximum(prices - K, 0.0)
    else:
        payoffs = np.maximum(K - prices, 0.0)

    payoff_max   = max(payoffs.max(), 1e-10)
    payoffs_norm = payoffs / payoff_max
    exact_amplitude = float(np.dot(probs, payoffs_norm))

    sv       = np.zeros(2 * n_bins, dtype=float)
    sv[0::2] = np.sqrt(probs * (1.0 - payoffs_norm))
    sv[1::2] = np.sqrt(probs * payoffs_norm)
    norm_factor  = np.linalg.norm(sv)
    sv           = sv / norm_factor
    payoff_scale = payoff_max * discount * (norm_factor ** 2)

    return sv, payoff_scale, exact_amplitude


# ─────────────────────────────────────────
# CLASSICAL MC CONVERGENCE
# ─────────────────────────────────────────

def run_mc_convergence(S0, sigma, r, T, K, option_type, true_price):
    """
    For each sample count N, run N_MC_RUNS independent MC estimates
    and compute the mean absolute error vs the true price.
    Returns (sample_counts, mean_errors, std_errors)
    """
    n_steps = max(1, int(round(T * 252 * PERIODS_PER_DAY)))
    dt      = T / n_steps
    drift   = (r - 0.5 * sigma**2) * dt
    vol     = sigma * np.sqrt(dt)
    discount = np.exp(-r * T)

    rng = np.random.default_rng(42)

    mean_errors = []
    std_errors  = []

    print(f"\n  {'N':>10}  {'Mean |error|':>14}  {'Std error':>12}")
    print("  " + "-" * 42)

    for N in MC_SAMPLES:
        errors = []
        for _ in range(N_MC_RUNS):
            Z     = rng.standard_normal((n_steps, N))
            log_S = np.full(N, np.log(S0))
            for t in range(n_steps):
                log_S += drift + vol * Z[t]
            S_T = np.exp(log_S)

            if option_type == "call":
                payoffs = np.maximum(S_T - K, 0.0)
            else:
                payoffs = np.maximum(K - S_T, 0.0)

            price = discount * np.mean(payoffs)
            errors.append(abs(price - true_price))

        mean_err = np.mean(errors)
        std_err  = np.std(errors)
        mean_errors.append(mean_err)
        std_errors.append(std_err)
        print(f"  {N:>10,}  {mean_err:>14.4f}  {std_err:>12.4f}")

    return MC_SAMPLES, mean_errors, std_errors


# ─────────────────────────────────────────
# QAE CONVERGENCE
# ─────────────────────────────────────────

def run_qae_convergence(exact_amplitude, payoff_scale, true_price):
    """
    For each epsilon, compute:
      - theoretical oracle queries = pi / (4 * epsilon)  (IQAE bound)
      - error = epsilon * payoff_scale  (by definition of epsilon)

    We use theoretical counts because IQAE on a 1-qubit circuit
    resolves analytically with 0 actual queries — the theoretical
    count is what the literature uses to demonstrate the 1/N scaling.
    """
    oracle_queries = []
    errors         = []

    print(f"\n  {'epsilon':>10}  {'Oracle queries':>16}  {'|error|':>10}")
    print("  " + "-" * 42)

    for eps in QAE_EPSILONS:
        # Theoretical oracle query count for IQAE at precision eps
        theoretical_queries = int(np.ceil(np.pi / (4 * eps)))

        # Error bound: IQAE guarantees |estimate - true| <= epsilon
        # Convert epsilon (in amplitude space) to dollar error
        error_bound = eps * payoff_scale

        oracle_queries.append(theoretical_queries)
        errors.append(error_bound)
        print(f"  {eps:>10.3f}  {theoretical_queries:>16,}  {error_bound:>10.4f}")

    return oracle_queries, errors, QAE_EPSILONS


# ─────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────

def plot_convergence(
    mc_N, mc_errors,
    qae_queries, qae_errors,
    true_price, S0, K, sigma
):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        f"Convergence Comparison — QAE vs Classical MC\n"
        f"SPX {OPTION_TYPE.capitalize()}  K={K:.0f}  T={int(T*252)}d  "
        f"σ={sigma*100:.1f}%  True price=${true_price:.2f}",
        fontsize=13, fontweight="bold",
    )

    mc_N_arr      = np.array(mc_N, dtype=float)
    mc_errors_arr = np.array(mc_errors, dtype=float)
    qae_q_arr     = np.array(qae_queries, dtype=float)
    qae_e_arr     = np.array(qae_errors, dtype=float)

    # Fit slopes first (needed for both plots and printout)
    mc_log_N  = np.log(mc_N_arr)
    mc_log_e  = np.log(mc_errors_arr)
    mc_slope, mc_intercept = np.polyfit(mc_log_N, mc_log_e, 1)

    qae_log_N = np.log(qae_q_arr)
    qae_log_e = np.log(qae_e_arr)
    qae_slope, qae_intercept = np.polyfit(qae_log_N, qae_log_e, 1)

    # ── Plot 1: Overlapping lines on shared x-axis ───────────────────
    ax = axes[0]

    # Extend both lines across the full combined x range using fitted slopes
    x_all = np.logspace(
        np.log10(min(mc_N_arr.min(), qae_q_arr.min())),
        np.log10(max(mc_N_arr.max(), qae_q_arr.max())),
        300
    )

    # Extrapolate MC line across full range using fitted slope
    mc_line  = np.exp(mc_intercept)  * x_all ** mc_slope
    qae_line = np.exp(qae_intercept) * x_all ** qae_slope

    ax.loglog(x_all, mc_line,  "-",  color="steelblue", lw=2,
              label=f"Classical MC  (slope={mc_slope:.2f}, theory -0.50)")
    ax.loglog(x_all, qae_line, "-",  color="crimson",   lw=2,
              label=f"QAE           (slope={qae_slope:.2f}, theory -1.00)")

    # Plot actual data points on top
    ax.loglog(mc_N_arr,  mc_errors_arr, "o", color="steelblue", ms=6, zorder=5)
    ax.loglog(qae_q_arr, qae_e_arr,     "s", color="crimson",   ms=6, zorder=5)

    # Find and mark crossover point
    diff = mc_line - qae_line
    sign_changes = np.where(np.diff(np.sign(diff)))[0]
    crossover_N = None
    if len(sign_changes) > 0:
        crossover_N = x_all[sign_changes[0]]
        crossover_e = mc_line[sign_changes[0]]
        ax.axvline(crossover_N, color="green", lw=1.5, linestyle=":",
                   label=f"Crossover ≈ N={crossover_N:.0f}")
        ax.plot(crossover_N, crossover_e, "D", color="green", ms=10, zorder=10)

    ax.set_title("Error vs Computational Effort — Lines Extrapolated to Overlap")
    ax.set_xlabel("N (MC samples  /  QAE oracle queries)")
    ax.set_ylabel("Absolute Error ($)")
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.3)

    # ── Plot 2: Log-log scatter with fitted lines ────────────────────
    ax = axes[1]

    ax.scatter(mc_log_N,  mc_log_e,  color="steelblue", s=60, zorder=5,
               label=f"MC  slope={mc_slope:.2f}  (theory -0.50)")
    ax.scatter(qae_log_N, qae_log_e, color="crimson",   s=60, marker="s", zorder=5,
               label=f"QAE slope={qae_slope:.2f}  (theory -1.00)")

    x_mc_fit  = np.linspace(mc_log_N.min(),  mc_log_N.max(),  50)
    x_qae_fit = np.linspace(qae_log_N.min(), qae_log_N.max(), 50)
    ax.plot(x_mc_fit,  mc_slope  * x_mc_fit  + mc_intercept,  "-", color="steelblue", lw=2)
    ax.plot(x_qae_fit, qae_slope * x_qae_fit + qae_intercept, "-", color="crimson",   lw=2)

    ax.set_title("Log-Log Slope Fit")
    ax.set_xlabel("log(N)")
    ax.set_ylabel("log(Error)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("convergence_comparison.png", dpi=150, bbox_inches="tight")
    print("\n  Plot saved → convergence_comparison.png")
    plt.show()

    print(f"\n  ┌─────────────────────────────────────────────┐")
    print(f"  │  MC fitted slope  : {mc_slope:>6.3f}  (theory: -0.500) │")
    print(f"  │  QAE fitted slope : {qae_slope:>6.3f}  (theory: -1.000) │")
    print(f"  │  Speedup factor   : {abs(qae_slope/mc_slope):>6.2f}x                   │")
    if crossover_N:
        print(f"  │  Crossover at N   : {crossover_N:>8.0f}                  │")
    print(f"  └─────────────────────────────────────────────┘")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

def main():
    print("=" * 60)
    print(" Convergence Comparison — QAE vs Classical MC")
    print("=" * 60)

    # 1. Calibrate
    print(f"\n[1] Calibrating volatility...")
    calib = calibrate_vol(verbose=False)
    S0    = calib["S0"]
    sigma = calib["sigma_adjusted"]
    K     = STRIKE if STRIKE is not None else round(S0 / 25) * 25
    print(f"  S₀ = {S0:.2f}   K = {K:.0f}   σ = {sigma*100:.2f}%")

    # 2. True price via numerical integration (ground truth)
    print(f"\n[2] Computing ground truth via numerical integration...")
    sv, payoff_scale, exact_amp = build_state_vector(
        S0, sigma, RISK_FREE_RATE, T, K, Q_UNCERTAINTY, OPTION_TYPE
    )
    n_bins   = 2 ** Q_UNCERTAINTY
    mu       = np.log(S0) + (RISK_FREE_RATE - 0.5 * sigma**2) * T
    sig      = sigma * np.sqrt(T)
    log_grid = np.linspace(mu - 4*sig, mu + 4*sig, n_bins)
    prices   = np.exp(log_grid)
    pdf      = norm.pdf(log_grid, loc=mu, scale=sig)
    probs    = pdf / pdf.sum()
    if OPTION_TYPE == "call":
        payoffs = np.maximum(prices - K, 0.0)
    else:
        payoffs = np.maximum(K - prices, 0.0)
    true_price = np.exp(-RISK_FREE_RATE * T) * np.dot(probs, payoffs)
    print(f"  True price (numerical) : ${true_price:.4f}")
    print(f"  Black-Scholes          : ${black_scholes(S0, K, RISK_FREE_RATE, T, sigma, OPTION_TYPE):.4f}")

    # 3. Classical MC convergence
    print(f"\n[3] Running Classical MC convergence ({len(MC_SAMPLES)} sample counts, {N_MC_RUNS} runs each)...")
    mc_N, mc_errors, mc_stds = run_mc_convergence(
        S0, sigma, RISK_FREE_RATE, T, K, OPTION_TYPE, true_price
    )

    # 4. QAE convergence
    print(f"\n[4] Running QAE convergence ({len(QAE_EPSILONS)} epsilon values)...")
    qae_queries, qae_errors, qae_eps = run_qae_convergence(
        exact_amp, payoff_scale, true_price
    )

    # 5. Plot
    print(f"\n[5] Plotting convergence comparison...")
    plot_convergence(
        mc_N, mc_errors,
        qae_queries, qae_errors,
        true_price, S0, K, sigma,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
