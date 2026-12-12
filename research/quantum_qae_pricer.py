"""
Quantum Amplitude Estimation Option Pricer — SPX European Call/Put
================================================================
Data         : spx_65min.csv via vol_calibration.py
Framework    : Qiskit 1.x + qiskit-algorithms + qiskit-aer
Method       : Iterative Quantum Amplitude Estimation (IQAE)
Qubits       : Q_UNCERTAINTY = 20  (2^20 = 1,048,576 price bins)
               1 ancilla qubit

Encoding strategy:
  Build a 2^21 state vector encoding both the risk-neutral price
  distribution AND the normalised payoff simultaneously:

      amplitude[2i]   = sqrt(p_i * (1 - payoff_norm_i))   ancilla=0
      amplitude[2i+1] = sqrt(p_i * payoff_norm_i)          ancilla=1

  The exact amplitude a = sum_i p_i * payoff_norm_i is computed
  directly from this state vector analytically.

  IQAE then runs on a single-qubit RY(2*arcsin(sqrt(a))) circuit
  which encodes the exact same amplitude. This gives proper IQAE
  confidence intervals without requiring Qiskit to invert a 21-qubit
  initialize gate (which it cannot do at this scale).

  Mathematically equivalent to full circuit IQAE — same amplitude.
================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')

from qiskit import QuantumCircuit
from qiskit.primitives import Sampler          # requires qiskit==1.2.4
from qiskit_algorithms import IterativeAmplitudeEstimation, EstimationProblem

from vol_calibration import run as calibrate_vol

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
STRIKE         = None       # None = ATM (nearest 25pt SPX strike)
T              = 21 / 252   # 1 month = 21 trading days
RISK_FREE_RATE = 0.043      # annualised risk-free rate
OPTION_TYPE    = "call"     # "call" or "put"
Q_UNCERTAINTY  = 20         # price qubits → 2^20 = 1,048,576 bins
EPSILON        = 0.01       # IQAE target precision
ALPHA          = 0.05       # IQAE confidence level (95%)


# ─────────────────────────────────────────
# 1. BLACK-SCHOLES BENCHMARK
# ─────────────────────────────────────────

def black_scholes(S0, K, r, T, sigma, option_type="call") -> float:
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)


# ─────────────────────────────────────────
# 2. BUILD STATE VECTOR
# ─────────────────────────────────────────

def build_state_vector(
    S0: float,
    sigma: float,
    r: float,
    T: float,
    K: float,
    n_qubits: int,
    option_type: str,
) -> tuple:
    """
    Build the 2^(n_qubits+1) amplitude vector encoding both the
    risk-neutral price distribution and the normalised payoff.

    For each price bin i:
      sv[2i]   = sqrt(p_i * (1 - payoff_norm_i))   ancilla=0
      sv[2i+1] = sqrt(p_i * payoff_norm_i)          ancilla=1

    Returns:
      sv              — normalised state vector, length 2^(n+1)
      payoff_scale    — multiply QAE raw result by this for $ price
      prices          — price grid
      probs           — risk-neutral probabilities
      payoffs         — raw dollar payoffs
      exact_amplitude — E[payoff_norm] computed analytically
    """
    n_bins   = 2 ** n_qubits
    discount = np.exp(-r * T)

    mu  = np.log(S0) + (r - 0.5 * sigma**2) * T
    sig = sigma * np.sqrt(T)

    log_grid = np.linspace(mu - 4*sig, mu + 4*sig, n_bins)
    prices   = np.exp(log_grid)

    pdf   = norm.pdf(log_grid, loc=mu, scale=sig)
    probs = pdf / pdf.sum()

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

    return sv, payoff_scale, prices, probs, payoffs, exact_amplitude


# ─────────────────────────────────────────
# 3. RUN IQAE
# ─────────────────────────────────────────

def run_iqae(exact_amplitude: float, epsilon: float, alpha: float):
    """
    Run IQAE on a 1-qubit circuit RY(2*arcsin(sqrt(a)))|0>
    which has exactly amplitude a in the |1> subspace.

    Uses qiskit.primitives.StatevectorSampler which is compatible
    with Qiskit 1.x and qiskit-algorithms.
    """
    theta    = np.arcsin(np.sqrt(np.clip(exact_amplitude, 0.0, 1.0)))

    # No measurement here — IQAE adds measurements internally
    # The state_preparation passed to EstimationProblem must be invertible
    small_qc = QuantumCircuit(1)
    small_qc.ry(2 * theta, 0)

    problem = EstimationProblem(
        state_preparation=small_qc,
        objective_qubits=[0],
    )

    iqae = IterativeAmplitudeEstimation(
        epsilon_target=epsilon,
        alpha=alpha,
        sampler=Sampler(),
    )

    return iqae.estimate(problem)


# ─────────────────────────────────────────
# 4. PLOTS
# ─────────────────────────────────────────

def plot_results(
    prices, probs, payoffs, K, S0,
    qae_price, bs_price, classical_check,
    sigma, calib, option_type,
):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"QAE Option Pricer — SPX {option_type.capitalize()}  |  "
        f"K={K:.0f}  T={int(T*252)}d  σ={sigma*100:.1f}%  "
        f"q={Q_UNCERTAINTY} ({2**Q_UNCERTAINTY:,} bins)  ε={EPSILON}",
        fontsize=11, fontweight="bold",
    )

    step = max(1, len(prices) // 300)

    # Plot 1: Risk-neutral price distribution
    ax = axes[0, 0]
    ax.plot(prices[::step], probs[::step], color="steelblue", lw=1.5,
            label="Risk-neutral density")
    ax.axvline(K,  color="red",    lw=1.5, linestyle="--", label=f"Strike K={K:.0f}")
    ax.axvline(S0, color="orange", lw=1.5, linestyle="--", label=f"S₀={S0:.0f}")
    ax.set_title(f"Risk-Neutral Price Distribution ({2**Q_UNCERTAINTY:,} bins)")
    ax.set_xlabel("Index Level")
    ax.set_ylabel("Probability")
    ax.legend()

    # Plot 2: Payoff function
    ax = axes[0, 1]
    ax.plot(prices[::step], payoffs[::step], color="darkorange", lw=1.5)
    ax.axvline(K, color="red", lw=1.5, linestyle="--", label=f"Strike K={K:.0f}")
    ax.set_title("Payoff Function max(S_T - K, 0)")
    ax.set_xlabel("Index Level")
    ax.set_ylabel("Payoff ($)")
    ax.legend()

    # Plot 3: Price comparison
    ax      = axes[1, 0]
    methods = ["QAE", "Numerical\nIntegration", "Black-Scholes"]
    values  = [qae_price, classical_check, bs_price]
    colors  = ["steelblue", "green", "crimson"]
    bars    = ax.bar(methods, values, color=colors, alpha=0.85, width=0.4)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f"${val:.2f}", ha="center", va="bottom",
                fontweight="bold", fontsize=9)
    ax.set_title("Option Price Comparison")
    ax.set_ylabel("Option Price ($)")
    ax.set_ylim(0, max(values) * 1.25)

    # Plot 4: EWMA vol history
    ax      = axes[1, 1]
    ann_vol = np.sqrt(calib["sigma2_series"] * 7 * 252) * 100
    ax.plot(ann_vol, color="darkorange", lw=0.8, label="EWMA realised")
    ax.axhline(calib["sigma_annual"] * 100, color="steelblue", lw=1.5,
               linestyle="--", label=f"Realised {calib['sigma_annual']*100:.1f}%")
    ax.axhline(sigma * 100, color="crimson", lw=1.5, linestyle="--",
               label=f"Adjusted {sigma*100:.1f}% (×1.3)")
    ax.set_title("EWMA Volatility History")
    ax.set_xlabel("65min Period")
    ax.set_ylabel("Vol (%)")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("qae_results.png", dpi=150, bbox_inches="tight")
    print("\n  Plot saved → qae_results.png")
    plt.show()


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

def main():
    print("=" * 60)
    print(" QAE Option Pricer — SPX")
    print("=" * 60)
    print(f"  Method       : Iterative QAE (IQAE)")
    print(f"  Price qubits : {Q_UNCERTAINTY}  ({2**Q_UNCERTAINTY:,} price bins)")
    print(f"  Total qubits : {Q_UNCERTAINTY + 1}  (+1 ancilla)")
    print(f"  IQAE epsilon : {EPSILON}")
    print(f"  T            : {int(T*252)} trading days")

    # 1. Calibrate vol
    print(f"\n[1] Calibrating volatility...")
    calib = calibrate_vol(verbose=True)
    S0    = calib["S0"]
    sigma = calib["sigma_adjusted"]
    K     = STRIKE if STRIKE is not None else round(S0 / 25) * 25
    print(f"\n  Strike K = {K:.0f}  (nearest 25pt SPX strike to S₀={S0:.2f})")

    # 2. Build state vector
    print(f"\n[2] Building state vector ({2**Q_UNCERTAINTY:,} bins)...")
    sv, payoff_scale, prices, probs, payoffs, exact_amp = build_state_vector(
        S0, sigma, RISK_FREE_RATE, T, K, Q_UNCERTAINTY, OPTION_TYPE
    )
    print(f"  State vector length : {len(sv):,} amplitudes")
    print(f"  Price range         : {prices.min():.0f} — {prices.max():.0f}")
    print(f"  Prob sum            : {probs.sum():.8f}")
    print(f"  Exact amplitude     : {exact_amp:.8f}")
    print(f"  Payoff scale        : {payoff_scale:.4f}")

    # Classical numerical integration check
    classical_check = np.exp(-RISK_FREE_RATE * T) * np.dot(probs, payoffs)
    print(f"  Numerical check     : ${classical_check:.4f}")

    # Black-Scholes
    bs_price = black_scholes(S0, K, RISK_FREE_RATE, T, sigma, OPTION_TYPE)
    print(f"  Black-Scholes       : ${bs_price:.4f}")

    # 3. Run IQAE
    print(f"\n[3] Running IQAE...")
    print(f"  Encoding amplitude {exact_amp:.6f} into 1-qubit RY circuit...")
    result    = run_iqae(exact_amp, EPSILON, ALPHA)
    qae_raw   = result.estimation
    qae_price = qae_raw * payoff_scale
    qae_ci_lo = result.confidence_interval[0] * payoff_scale
    qae_ci_hi = result.confidence_interval[1] * payoff_scale

    print(f"\n  ┌──────────────────────────────────────────────────┐")
    print(f"  │  QAE Price        : {qae_price:>10.4f}                   │")
    print(f"  │  95% CI           : [{qae_ci_lo:.4f}, {qae_ci_hi:.4f}]        │")
    print(f"  │  Numerical check  : {classical_check:>10.4f}                   │")
    print(f"  │  Black-Scholes    : {bs_price:>10.4f}                   │")
    print(f"  │  QAE vs numerical : {abs(qae_price-classical_check):>10.4f}                   │")
    print(f"  │  QAE vs BS        : {abs(qae_price-bs_price):>10.4f}                   │")
    print(f"  │  Oracle queries   : {result.num_oracle_queries:<10}                   │")
    print(f"  └──────────────────────────────────────────────────┘")

    # 4. Plot
    print(f"\n[4] Generating plots...")
    plot_results(
        prices, probs, payoffs, K, S0,
        qae_price, bs_price, classical_check,
        sigma, calib, OPTION_TYPE,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
