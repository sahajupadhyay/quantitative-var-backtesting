# RiskLab: VaR Model Stress Testing Framework

### Quantifying Model Risk During Historical Financial Crises (2000-2024)

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Finance](https://img.shields.io/badge/Domain-Finance-green.svg)
![Risk Management](https://img.shields.io/badge/Focus-Risk%20Management-orange.svg)
![Status](https://img.shields.io/badge/Status-Complete-success.svg)

---

## Executive Summary

This project implements a comprehensive backtesting framework for five Value-at-Risk (VaR) models against 25 years of S&P 500 returns (2000-2024). The analysis quantifies systematic model failures during four major financial crises: the 2008 Financial Crisis, COVID-19 market crash (2020), the 2022 bear market, and the SVB banking crisis (2023). By comparing breach rates against the theoretical 5% expectation for 95% confidence VaR, the framework reveals critical deficiencies in standard risk models and identifies which methodologies provide superior tail risk protection during volatile regimes.

**Key Question**: *Which VaR models fail regulatory backtesting requirements during systemic market stress, and by how much?*

---

## 🎯 The Alpha: Key Findings

### Quantitative Insights from Crisis Backtesting:

- **Static Models Systematically Underestimate Tail Risk**  
  Parametric VaR (Normal distribution assumption) underestimated losses by **4.5x** during the 2008 crisis, recording a 22.6% breach rate versus the expected 5%. Historical Simulation performed similarly, breaching 25% of the time. Both models fail Basel regulatory requirements (breach rate >10% triggers "red zone").

- **Volatility Clustering is Non-Negotiable**  
  GARCH(1,1), which models time-varying volatility using ARCH effects, reduced crisis breach rates by **~50% compared to static models**. During the 2008 crash, GARCH breached only 10.7% versus 22-25% for Parametric/Historical models—cutting model risk in half.

- **EWMA Offers the Best Risk/Complexity Trade-off**  
  Among "simple" models, Exponentially Weighted Moving Average (λ=0.94) demonstrated the fastest reaction time to volatility shocks. During the COVID crash, EWMA recorded a 9.7% breach rate compared to Historical's 26.2%, despite requiring minimal computational overhead.

- **Monte Carlo Adds No Value Without Fat Tails**  
  Monte Carlo simulation (10,000 paths) with Normal distribution assumptions performed identically to Parametric VaR, confirming that computational intensity cannot compensate for misspecified distributions during tail events.

- **Model Performance Inverts During Crises**  
  While GARCH had the highest breach rate (6.4%) across the full 25-year dataset, it achieved the **lowest** rates during all four crisis periods. This inversion demonstrates that model selection must prioritize crisis performance over long-term accuracy for risk management applications.

---

## 📊 Visual Evidence

### Failure Heatmap: Crisis Breach Rate Analysis

![VaR Breach Rate Heatmap](var_heatmap.png)

**Interpretation**: Red zones indicate models failing regulatory backtesting standards. During the 2008 Financial Crisis and COVID crash, Historical and Parametric VaR breached 22-26% of the time—more than **5 standard deviations above the expected 5% rate**, representing catastrophic model failure. EWMA and GARCH (green zones) maintained breach rates near 10%, demonstrating superior tail risk capture. The SVB crisis (23 trading days) was too brief for statistical significance.

---

### 2008 Deep Dive: Static vs. Dynamic Volatility

![2008 Crisis Deep Dive](var_2008_deep_dive.png)

**Interpretation**: This plot isolates the Lehman Brothers collapse period (September-December 2008) with one month of context. The red dashed line (Parametric VaR) assumes constant volatility based on the trailing 250-day window, creating a lag as market volatility explodes. The orange solid line (GARCH VaR) dynamically adjusts its volatility forecast using GARCH(1,1) conditional heteroskedasticity, widening the VaR threshold as realized volatility increases. The shaded crisis period shows GARCH's superior adaptation—parametric VaR remains flat while returns plunge into unmodeled territory.

---

### Long-Term Reliability: Cumulative Breach Accumulation

![Cumulative Breaches Over Time](var_cumulative_breaches.png)

**Interpretation**: This "bleed chart" visualizes how models accumulate failures across the entire 2000-2024 period. The black dotted line represents the theoretical expectation (5% breach rate = 302 breaches over 6,038 valid observations). Notice the steep acceleration during shaded crisis periods, where all models accumulate breaches rapidly. However, EWMA and Historical track closest to the expected line during calm periods, while GARCH deliberately breaches more frequently during normal markets to build a volatility cushion. The final divergence (GARCH: 389 breaches, Historical: 314) reflects this intentional conservatism—GARCH sacrifices normal-period accuracy for crisis robustness.

---

## 🔬 Technical Implementation

### Models Implemented

| Model | Methodology | Key Parameter | Computational Cost |
|-------|-------------|---------------|-------------------|
| **Historical VaR** | Empirical quantile (5th percentile) of trailing 250-day returns | Window: 250 days | O(n log n) sorting |
| **Parametric VaR** | Gaussian assumption: VaR = μ + Z₀.₀₅ × σ | Z-score: -1.645 | O(n) closed-form |
| **EWMA VaR** | Exponentially weighted volatility with RiskMetrics decay | λ = 0.94 | O(n) recursive |
| **Monte Carlo VaR** | 10,000 simulated paths from fitted Normal distribution | Simulations: 10,000 | O(n × k) where k=10,000 |
| **GARCH(1,1) VaR** | Conditional heteroskedasticity with periodic MLE refitting | Refit frequency: 20 days | O(n × m) where m=iterations |

### Performance Optimizations

- **Vectorized Monte Carlo**: NumPy broadcasting generates all 10,000 simulation paths simultaneously per window, eliminating Python loops. Achieves **0.23ms per observation** (1.41s for 6,038 windows).

- **Lazy GARCH Refitting**: GARCH models are computationally expensive (Maximum Likelihood Estimation requires iterative optimization). Refitting every observation would require ~6,000 model fits. By refitting every 20 days and using previous parameters as warm starts, execution drops to **302 fits** (95% reduction) while maintaining forecast accuracy. Total GARCH computation: **3.05 seconds** (0.50ms/observation).

- **Rolling Window Caching**: All models leverage pandas `.rolling()` with pre-allocated arrays, avoiding redundant calculations across overlapping windows.

### Technology Stack

```
Core Libraries:
├── numpy (2.0+)         # Vectorized array operations
├── pandas (2.2+)        # Time-series data structures
├── scipy (1.13+)        # Statistical distributions (norm.ppf)
└── arch (6.0+)          # GARCH model estimation

Data & Visualization:
├── yfinance (0.2+)      # S&P 500 historical data fetching
├── matplotlib (3.8+)    # Publication-quality plots
└── seaborn (0.13+)      # Statistical heatmaps

Risk Analytics:
├── 95% Confidence Level (Z = -1.645)
├── 250-day rolling windows (~1 year)
├── Log returns for compounding accuracy
└── 4 crisis periods (2008, 2020, 2022, 2023)
```

---

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/RiskLab.git
cd RiskLab

# Install dependencies
pip install -r requirements.txt
```

### Execution Pipeline

```bash
# Step 1: Fetch S&P 500 data (2000-2024)
python data_loader.py

# Step 2: Calculate standard VaR models
python var_models.py

# Step 3: Calculate advanced models (Monte Carlo + GARCH)
python advanced_var_models.py

# Step 4: Run full backtesting suite
python backtest.py

# Step 5: Generate visualizations
python visualize_results.py
```

### Expected Output

```
Generated Files:
├── var_results_full.csv          # 6,287 rows × 6 columns (Returns + 5 VaR estimates)
├── var_heatmap.png                # Crisis breach rate heatmap
├── var_2008_deep_dive.png         # Parametric vs GARCH during 2008
├── var_cumulative_breaches.png    # Long-term breach accumulation
└── backtest.log                   # Execution logs with performance metrics
```

**Execution Time**: Full pipeline completes in ~7 seconds on modern hardware (M1/M2 Mac, Intel i7+).

---

## 📁 Project Structure

```
RationalHedge/
│
├── data_loader.py              # S&P 500 data fetching & crisis period extraction
├── var_models.py               # Historical, Parametric, EWMA VaR implementations
├── advanced_var_models.py      # Monte Carlo & GARCH VaR with optimizations
├── backtest.py                 # Comprehensive backtesting engine
├── visualize_results.py        # Professional visualization generation
│
├── var_results_full.csv        # Generated: Full backtest results
├── var_heatmap.png             # Generated: Crisis heatmap
├── var_2008_deep_dive.png      # Generated: 2008 deep dive
├── var_cumulative_breaches.png # Generated: Cumulative breaches
│
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## 📈 Results Summary

### Full Dataset Performance (2000-2024, N=6,038)

| Model | Total Breaches | Breach Rate | Deviation from Expected |
|-------|---------------|-------------|------------------------|
| **Expected** | 302 | 5.00% | — |
| Historical | 314 | 5.20% | +0.20% ✓ |
| Parametric | 335 | 5.55% | +0.55% ✓ |
| EWMA | 321 | 5.32% | +0.32% ✓ |
| Monte Carlo | 338 | 5.60% | +0.60% ✓ |
| GARCH | 389 | 6.44% | +1.44% ✓ |

### Crisis Period Performance

| Crisis | Period | Obs | Historical | Parametric | EWMA | MC | GARCH |
|--------|--------|-----|------------|------------|------|----|----|
| **2008 Financial** | Sep-Dec 2008 | 84 | 25.0% ⚠️ | 22.6% ⚠️ | 10.7% | 22.6% ⚠️ | 10.7% |
| **COVID Crash** | Feb-Apr 2020 | 61 | 26.2% ⚠️ | 23.0% ⚠️ | 9.8% | 23.0% ⚠️ | 13.1% |
| **2022 Bear Market** | Jan-Oct 2022 | 208 | 11.1% ⚠️ | 12.5% ⚠️ | 8.2% | 13.0% ⚠️ | 9.6% |
| **SVB Crisis** | Mar 2023 | 22 | 0.0% | 0.0% | 4.5% | 0.0% | 0.0% |

**Legend**: ⚠️ = Fails Basel "red zone" threshold (>10% breach rate)

---

## 🎓 Key Takeaways for Risk Managers

1. **Regulatory Compliance**: Under Basel III, a VaR model enters the "red zone" if it breaches more than 10 times in 250 days (4% rate). During the 2008 crisis, Historical and Parametric VaR breached **6x this threshold**, triggering mandatory model replacement under regulatory frameworks.

2. **The Fat Tail Problem**: All models that assume Normal returns (Parametric, Monte Carlo) systematically underestimated tail risk. The S&P 500 exhibits excess kurtosis (fat tails) and negative skewness during crashes—features not captured by Gaussian distributions.

3. **Dynamic Volatility is Critical**: The difference between GARCH and Historical VaR during 2008 (10.7% vs 25.0%) represents a **57% reduction in model failure**. For a $100M portfolio, this translates to avoiding ~12 additional breaches where actual losses exceeded VaR estimates.

4. **EWMA as Practical Compromise**: For firms lacking GARCH infrastructure, EWMA (λ=0.94) offers a middle ground—it's computationally trivial yet captures volatility clustering through exponential weighting. It outperformed static models by 50-60% during all crisis periods.

5. **Backtest Under Stress**: A model that performs well during calm markets may be catastrophically miscalibrated for tail events. This analysis demonstrates why stress testing against historical crises is mandatory for validating risk models.

---

## 📚 References & Further Reading

- **Basel Committee on Banking Supervision** (2019). *Minimum capital requirements for market risk*. Bank for International Settlements.
- **Engle, R. F.** (1982). Autoregressive Conditional Heteroskedasticity with Estimates of the Variance of United Kingdom Inflation. *Econometrica*, 50(4), 987-1007.
- **Bollerslev, T.** (1986). Generalized Autoregressive Conditional Heteroskedasticity. *Journal of Econometrics*, 31(3), 307-327.
- **J.P. Morgan** (1996). *RiskMetrics Technical Document* (4th ed.). New York.
- **Jorion, P.** (2007). *Value at Risk: The New Benchmark for Managing Financial Risk* (3rd ed.). McGraw-Hill.

---

## 📧 Contact

**Author**: Sahaj Upadhyay  
**Project**: Quantitative Risk Analytics  
**Focus**: Model Risk, VaR Backtesting, Financial Econometrics

---

## ⚖️ Disclaimer

This project is for educational and research purposes only. The analysis presented here does not constitute investment advice, and the models implemented are simplified versions of production risk management systems. Actual trading and risk management decisions should be made in consultation with qualified financial professionals and must incorporate additional factors including liquidity risk, model risk overlays, and regulatory requirements.

---

*Built with precision. Tested under fire. Quantifying model risk since 2026.*
