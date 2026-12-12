from scipy.optimize import brentq
from scipy.stats import norm
import numpy as np

def bs_call(S0, K, r, T, sigma):
    d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return S0*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)

# Find implied vol
S0, K, r, T = 6624.71, 6625, 0.043, 21/252
market_price = 165

iv = brentq(lambda s: bs_call(S0, K, r, T, s) - market_price, 0.01, 2.0)
print(f"Implied vol: {iv*100:.2f}%")