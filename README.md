# Quantum Amplitude Estimation for Option Pricing

Pricing a one-month S&P 500 call option three ways (quantum amplitude estimation, classical Monte
Carlo and Black-Scholes) on real market data, then comparing how fast each method's error shrinks
as you spend more computation on it.

**See it:** [quantum.ryanjeffery.dev](https://quantum.ryanjeffery.dev). It's an eight-page
interactive presentation of our findings. Use the arrow keys to move between pages, or press F for
full screen.

![Tour of the dashboard](docs/demo.gif)

## Background

This was a research project at the Western Quantum Club. I led a three-person team with Jaydon
and Matthew, and we presented it at the Canadian Tech Summit.

![Our booth at the Canadian Tech Summit](docs/summit.jpg)

**This project was vibe coded:** all of the code was written with AI coding tools. The Python
scripts are the research itself (calibration, the classical and quantum pricers, and the
convergence study), and the dashboard exists to show what we found.

## What we found

All numbers are for an at-the-money SPX call (strike 6,625, 21 trading days to expiry), using
market data up to March 18, 2026.

| Method | Price |
| --- | --- |
| Quantum amplitude estimation (simulated) | $173.53 |
| Classical Monte Carlo, 100,000 paths | $173.47 |
| Black-Scholes | $173.58 |
| Market mid (TradingView) | $173.70 |

- **The methods agree.** All three models land within $0.25 of the market mid, and the QAE price is
  0.1% away from it, once volatility is calibrated properly (see below).
- **The error scaling is the point.** Monte Carlo's error falls as 1/√N: to halve the error you
  need four times as many samples. Our measured slope was −0.528, against a theoretical −0.5.
  Amplitude estimation's error falls as 1/N, a quadratic speedup, so halving the error only takes
  twice as many queries.
- **Volatility had to be calibrated, not assumed.** We fitted an EWMA volatility model to 3,525
  65-minute SPX bars, choosing its decay factor by maximum likelihood (λ = 0.9717). That gives a
  realised volatility of 16.33%. Option markets price in more than realised volatility, so we
  applied the usual ×1.3 volatility risk premium, which brings it to 21.22%. That's what lines the
  models up with the market.

### What this does and doesn't show

- The quantum part ran on Qiskit's simulator, not on quantum hardware. Qiskit can't build the
  amplitude-estimation operator from a 21-qubit state preparation of this size, so the pricer
  builds the encoded state, computes its amplitude exactly, and runs iterative amplitude estimation
  (IQAE) on a single-qubit circuit with that same amplitude. The QAE price therefore matches a fine-grained numerical integration of the
  payoff.
- The Monte Carlo convergence points are measured: the mean error over 20 runs at each sample
  count. The QAE convergence points are IQAE's theoretical query count for each target precision,
  π/(4ε), because a simulated circuit resolves without needing real queries. The 1/N line is the
  known theoretical result rather than something we measured on a quantum computer.

## What's in here

```
research/    Python: calibration, pricers, convergence study, and the plots they produce
dashboard/   React + Vite presentation of the results (the site above)
docs/        The demo GIF and photo used in this README
```

| Script | What it does |
| --- | --- |
| `vol_calibration.py` | Loads the SPX data, fits the EWMA decay factor by maximum likelihood, and returns σ and the other parameters every other script uses |
| `classical_mc_pricer.py` | Prices the option by simulating 100,000 risk-neutral GBM paths, and checks the result against Black-Scholes |
| `quantum_qae_pricer.py` | Encodes the price distribution and payoff into 2²⁰ price bins and prices the option with IQAE in Qiskit |
| `convergence_comparison.py` | Measures Monte Carlo error against sample count, sets it beside the QAE query bound, and fits both slopes |
| `implied_vol.py` | Backs out the implied volatility from a quoted market price for the option |
| `scenario_prices.py` | Black-Scholes prices for the high- and low-volatility scenarios on the dashboard |
| `mc_basics.py` | A first, textbook Monte Carlo pricer that shows the 1/√N error on a simple example |
| `export_ewma.py` | Writes the daily volatility series that the dashboard's Volatility page plots |

`spx_65min.csv` holds the closing prices of the 65-minute SPX bars we used (date, time, close).
`garch_mc_results.png` is from an earlier experiment with a GARCH(1,1) model on Apple stock; its
script isn't included.

## Running it

**Research scripts** (Python 3.9 to 3.12):

```bash
cd research
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python vol_calibration.py
python classical_mc_pricer.py
python quantum_qae_pricer.py
python convergence_comparison.py   # takes a minute or two
```

Each pricer prints its results and saves its plots to the `research` folder.

**Dashboard** (Node 22+):

```bash
cd dashboard
npm install
npm run dev      # http://localhost:5173
```

The dashboard shows results from the Python runs; it doesn't recompute them in the browser.
Changes pushed to `main` are built and published to the site automatically.

## Contributing

This is a personal portfolio project and doesn't take contributions: issues are off and outside
pull requests are closed automatically. You're welcome to read the code and fork it.
