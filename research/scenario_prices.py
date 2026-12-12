from vol_calibration import run
import numpy as np
from scipy.stats import norm

calib = run(verbose=False)
S0 = calib['S0']
r = 0.043
T = 21/252

for label, sigma_pct in [("highvol", 42.1), ("lowvol", 11.8)]:
    sigma = sigma_pct / 100
    K = round(S0 / 25) * 25
    d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    bs = S0*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    print(f"{label}: K={K}, bs={bs:.4f}")