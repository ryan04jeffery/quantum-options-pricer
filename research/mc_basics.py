import numpy as np
import matplotlib.pyplot as plt

def monte_carlo_option_price(S0, K, T, r, sigma, num_simulations):
    """
    Price a European call option using Monte Carlo simulation.
    
    Parameters:
    S0: Current stock price
    K: Strike price
    T: Time to maturity (years)
    r: Risk-free rate
    sigma: Volatility
    num_simulations: Number of Monte Carlo paths
    
    Returns:
    option_price: Estimated option price
    std_error: Standard error of the estimate
    """
    # Generate random normal variables
    Z = np.random.standard_normal(num_simulations)
    
    # Simulate stock prices at maturity using geometric Brownian motion
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    
    # Calculate payoffs for call option
    payoffs = np.maximum(ST - K, 0)
    
    # Discount back to present value
    option_price = np.exp(-r * T) * np.mean(payoffs)
    
    # Calculate standard error
    std_error = np.exp(-r * T) * np.std(payoffs) / np.sqrt(num_simulations)
    
    return option_price, std_error


def convergence_analysis(S0, K, T, r, sigma, max_sims=100000):
    """
    Analyze how option price estimate converges as simulations increase.
    """
    # Test different numbers of simulations
    sim_counts = [100, 500, 1000, 5000, 10000, 50000, 100000]
    prices = []
    errors = []
    
    print("\n" + "="*60)
    print("CONVERGENCE ANALYSIS")
    print("="*60)
    print(f"{'Simulations':<15} {'Price':<15} {'Std Error':<15}")
    print("-"*60)
    
    for n in sim_counts:
        price, error = monte_carlo_option_price(S0, K, T, r, sigma, n)
        prices.append(price)
        errors.append(error)
        print(f"{n:<15} ${price:<14.4f} ${error:<14.4f}")
    
    return sim_counts, prices, errors


def plot_convergence(sim_counts, prices, errors):
    """
    Plot convergence of option price and error vs number of simulations.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Price convergence
    ax1.plot(sim_counts, prices, 'b-o', linewidth=2, markersize=8)
    ax1.set_xlabel('Number of Simulations', fontsize=12)
    ax1.set_ylabel('Option Price ($)', fontsize=12)
    ax1.set_title('Option Price Convergence', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xscale('log')
    
    # Plot 2: Standard error
    ax2.plot(sim_counts, errors, 'r-o', linewidth=2, markersize=8)
    ax2.set_xlabel('Number of Simulations', fontsize=12)
    ax2.set_ylabel('Standard Error ($)', fontsize=12)
    ax2.set_title('Standard Error vs Simulations', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    
    # Add reference line showing 1/sqrt(N) scaling
    theoretical_error = errors[0] * np.sqrt(sim_counts[0]) / np.sqrt(np.array(sim_counts))
    ax2.plot(sim_counts, theoretical_error, 'g--', linewidth=2, alpha=0.7, 
             label='Theoretical 1/√N scaling')
    ax2.legend(fontsize=10)
    
    plt.tight_layout()
    plt.savefig('monte_carlo_convergence.png', dpi=150, bbox_inches='tight')
    print("\n✓ Plot saved as 'monte_carlo_convergence.png'")
    plt.show()


def main():
    """
    Main function to run Monte Carlo option pricing.
    """
    print("\n" + "="*60)
    print("MONTE CARLO EUROPEAN CALL OPTION PRICER")
    print("="*60)
    
    # Option parameters
    S0 = 100      # Current stock price
    K = 105       # Strike price
    T = 1.0       # Time to maturity (1 year)
    r = 0.05      # Risk-free rate (5%)
    sigma = 0.20  # Volatility (20%)
    
    print("\nOption Parameters:")
    print(f"  Current Stock Price (S0): ${S0}")
    print(f"  Strike Price (K):         ${K}")
    print(f"  Time to Maturity (T):     {T} year")
    print(f"  Risk-free Rate (r):       {r*100}%")
    print(f"  Volatility (σ):           {sigma*100}%")
    
    # Run convergence analysis
    sim_counts, prices, errors = convergence_analysis(S0, K, T, r, sigma)
    
    # Single high-precision estimate
    print("\n" + "="*60)
    print("FINAL ESTIMATE (100,000 simulations)")
    print("="*60)
    final_price, final_error = monte_carlo_option_price(S0, K, T, r, sigma, 100000)
    print(f"Option Price: ${final_price:.4f} ± ${final_error:.4f}")
    print(f"95% Confidence Interval: [${final_price - 1.96*final_error:.4f}, "
          f"${final_price + 1.96*final_error:.4f}]")
    
    # Generate and show plot
    print("\nGenerating convergence plots...")
    plot_convergence(sim_counts, prices, errors)
    
    print("\n" + "="*60)
    print("Key Observations:")
    print("  • Error decreases as 1/√N (see log-log plot)")
    print("  • Doubling accuracy requires 4x more simulations")
    print("  • This is the bottleneck quantum computing could address")
    print("="*60 + "\n")


if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    main()