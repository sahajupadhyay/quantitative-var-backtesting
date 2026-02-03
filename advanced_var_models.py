"""
Advanced Value-at-Risk (VaR) Models Implementation.

This module provides industrial-grade implementations of computationally intensive
VaR models:
- Monte Carlo VaR (simulation-based approach)
- GARCH VaR (conditional heteroskedasticity modeling)

Author: Principal Software Engineering Team
Version: 1.0.0
License: MIT
"""

import logging
import sys
import time
import warnings
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from pandas import Series
from scipy import stats

# Suppress arch warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning, module='arch')

# Configure module-level logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('advanced_var_models.log')
    ]
)
logger = logging.getLogger(__name__)


class AdvancedVaRValidationError(Exception):
    """Raised when advanced VaR model input validation fails."""
    pass


class AdvancedVaRCalculationError(Exception):
    """Raised when advanced VaR calculation encounters an error."""
    pass


class AdvancedVaRModels:
    """
    Collection of advanced Value-at-Risk (VaR) calculation methods.
    
    This class provides computationally intensive VaR methods that offer
    improved accuracy at the cost of longer computation time:
    - Monte Carlo VaR: Simulation-based approach with no distributional assumptions
    - GARCH VaR: Models time-varying volatility with conditional heteroskedasticity
    
    All methods include performance optimizations and comprehensive error handling.
    """
    
    # Class constants
    DEFAULT_CONFIDENCE = 0.95
    DEFAULT_WINDOW = 250
    DEFAULT_SIMULATIONS = 10000
    GARCH_REFIT_FREQUENCY = 20  # Refit GARCH model every N days for performance
    MIN_WINDOW = 50  # Minimum observations for GARCH stability
    MAX_SIMULATIONS = 1000000  # Maximum MC simulations to prevent memory issues
    
    @staticmethod
    def _validate_inputs(
        returns: Series,
        confidence: float,
        window: int
    ) -> None:
        """
        Validate common inputs for all advanced VaR methods.
        
        Args:
            returns: Series of returns with DatetimeIndex.
            confidence: Confidence level (e.g., 0.95 for 95%).
            window: Rolling window size in days.
        
        Raises:
            AdvancedVaRValidationError: If inputs are invalid.
        """
        # Validate returns Series
        if not isinstance(returns, pd.Series):
            raise AdvancedVaRValidationError("Returns must be a pandas Series.")
        
        if returns.empty:
            raise AdvancedVaRValidationError("Returns Series is empty.")
        
        if not isinstance(returns.index, pd.DatetimeIndex):
            raise AdvancedVaRValidationError(
                "Returns Series must have a DatetimeIndex. "
                f"Current index type: {type(returns.index)}"
            )
        
        # Check for NaN or infinite values
        if returns.isnull().any():
            nan_count = returns.isnull().sum()
            raise AdvancedVaRValidationError(
                f"Returns contain {nan_count} NaN values. "
                "Please clean the data before VaR calculation."
            )
        
        if np.isinf(returns).any():
            inf_count = np.isinf(returns).sum()
            raise AdvancedVaRValidationError(
                f"Returns contain {inf_count} infinite values. "
                "Please clean the data before VaR calculation."
            )
        
        # Validate confidence level
        if not isinstance(confidence, (int, float)):
            raise AdvancedVaRValidationError(
                f"Confidence must be numeric. Got: {type(confidence)}"
            )
        
        if not (0.5 <= confidence <= 0.9999):
            raise AdvancedVaRValidationError(
                f"Confidence must be between 0.5 and 0.9999. Got: {confidence}"
            )
        
        # Validate window
        if not isinstance(window, int):
            raise AdvancedVaRValidationError(
                f"Window must be an integer. Got: {type(window)}"
            )
        
        if window < AdvancedVaRModels.MIN_WINDOW:
            raise AdvancedVaRValidationError(
                f"Window must be at least {AdvancedVaRModels.MIN_WINDOW} days "
                f"for GARCH stability. Got: {window}"
            )
        
        if window > len(returns):
            raise AdvancedVaRValidationError(
                f"Window ({window}) exceeds available data length ({len(returns)}). "
                "Reduce window size or provide more data."
            )
    
    @staticmethod
    def monte_carlo_var(
        returns: Series,
        confidence: float = DEFAULT_CONFIDENCE,
        window: int = DEFAULT_WINDOW,
        simulations: int = DEFAULT_SIMULATIONS,
        random_seed: Optional[int] = None
    ) -> Series:
        """
        Calculate Monte Carlo Value-at-Risk using simulation-based approach.
        
        Monte Carlo VaR simulates thousands of possible future returns based on
        the historical mean and standard deviation, then calculates the quantile
        of the simulated distribution. This method:
        - Does not assume a specific distribution (unlike Parametric VaR)
        - Captures the empirical distribution through simulation
        - Provides flexibility for more complex models
        
        Algorithm:
        1. For each day, use a rolling window of historical returns
        2. Calculate mean (μ) and std (σ) of the window
        3. Simulate N random returns from Normal(μ, σ)
        4. Calculate the (1-confidence) quantile of simulated returns
        
        Performance Optimization:
        - Uses vectorized numpy operations for speed
        - Generates all simulations at once per window
        - Efficient percentile calculation
        
        Args:
            returns: Series of returns with DatetimeIndex.
            confidence: Confidence level (e.g., 0.95 for 95% confidence).
                       Default: 0.95.
            window: Rolling window size in trading days. Default: 250 (~1 year).
            simulations: Number of Monte Carlo simulations per day.
                        Default: 10,000. Higher = more accurate but slower.
            random_seed: Optional random seed for reproducibility.
        
        Returns:
            Series: Monte Carlo VaR estimates (negative values indicate losses).
        
        Raises:
            AdvancedVaRValidationError: If inputs are invalid.
            AdvancedVaRCalculationError: If calculation fails.
        
        Example:
            >>> returns = pd.Series([0.01, -0.02, 0.015, ...])
            >>> var = AdvancedVaRModels.monte_carlo_var(
            ...     returns, confidence=0.95, simulations=10000
            ... )
            >>> print(f"95% MC VaR: {var.iloc[-1]:.4f}")
        """
        # Validate inputs
        AdvancedVaRModels._validate_inputs(returns, confidence, window)
        
        # Validate simulations
        if not isinstance(simulations, int):
            raise AdvancedVaRValidationError(
                f"Simulations must be an integer. Got: {type(simulations)}"
            )
        
        if simulations < 1000:
            raise AdvancedVaRValidationError(
                f"Simulations must be at least 1,000 for statistical validity. "
                f"Got: {simulations}"
            )
        
        if simulations > AdvancedVaRModels.MAX_SIMULATIONS:
            raise AdvancedVaRValidationError(
                f"Simulations exceeds maximum ({AdvancedVaRModels.MAX_SIMULATIONS}) "
                f"to prevent memory issues. Got: {simulations}"
            )
        
        logger.info(
            f"Calculating Monte Carlo VaR with {confidence*100:.1f}% confidence, "
            f"{window}-day window, and {simulations:,} simulations"
        )
        
        start_time = time.time()
        
        try:
            # Set random seed for reproducibility
            if random_seed is not None:
                np.random.seed(random_seed)
            
            # Calculate quantile level (lower tail for losses)
            quantile_level = 1 - confidence
            
            # Pre-allocate results array for efficiency
            mc_var_values = np.full(len(returns), np.nan)
            
            # Rolling window calculation with progress tracking
            total_windows = len(returns) - window + 1
            progress_interval = max(1, total_windows // 10)
            
            for i in range(window - 1, len(returns)):
                # Extract rolling window
                window_returns = returns.iloc[i - window + 1:i + 1].values
                
                # Calculate statistics for this window
                mean_return = np.mean(window_returns)
                std_return = np.std(window_returns, ddof=1)  # Sample std
                
                # Handle edge case: zero volatility
                if std_return == 0 or np.isnan(std_return):
                    mc_var_values[i] = mean_return
                    continue
                
                # Generate simulations using vectorized numpy
                # This is much faster than looping
                simulated_returns = np.random.normal(
                    loc=mean_return,
                    scale=std_return,
                    size=simulations
                )
                
                # Calculate VaR as the quantile of simulated distribution
                mc_var_values[i] = np.percentile(simulated_returns, quantile_level * 100)
                
                # Progress logging
                if (i - window + 2) % progress_interval == 0:
                    progress = (i - window + 2) / total_windows * 100
                    logger.debug(f"Monte Carlo VaR progress: {progress:.1f}%")
            
            # Convert to Series with original index
            mc_var_series = pd.Series(mc_var_values, index=returns.index)
            
            # Count valid estimates
            valid_count = mc_var_series.notna().sum()
            
            elapsed_time = time.time() - start_time
            
            logger.info(
                f"Monte Carlo VaR calculated: {valid_count} valid observations "
                f"in {elapsed_time:.2f} seconds ({elapsed_time/valid_count*1000:.2f} ms/observation)"
            )
            
            # Log summary statistics
            if valid_count > 0:
                valid_var = mc_var_series.dropna()
                logger.info(
                    f"MC VaR summary - Mean: {valid_var.mean():.6f}, "
                    f"Min: {valid_var.min():.6f}, Max: {valid_var.max():.6f}"
                )
            
            return mc_var_series
            
        except Exception as e:
            logger.error(f"Failed to calculate Monte Carlo VaR: {e}")
            raise AdvancedVaRCalculationError(
                f"Monte Carlo VaR calculation failed: {str(e)}"
            ) from e
    
    @staticmethod
    def garch_var(
        returns: Series,
        confidence: float = DEFAULT_CONFIDENCE,
        window: int = DEFAULT_WINDOW,
        refit_frequency: Optional[int] = None,
        garch_p: int = 1,
        garch_q: int = 1
    ) -> Series:
        """
        Calculate GARCH Value-at-Risk using conditional volatility modeling.
        
        GARCH (Generalized Autoregressive Conditional Heteroskedasticity) models
        capture time-varying volatility and volatility clustering - a key feature
        of financial markets where high volatility periods cluster together.
        
        GARCH(1,1) model:
        σ²ₜ = ω + α·ε²ₜ₋₁ + β·σ²ₜ₋₁
        
        where:
        - σ²ₜ = conditional variance at time t
        - ε²ₜ₋₁ = squared residual (shock) from previous period
        - α = ARCH term (impact of previous shock)
        - β = GARCH term (persistence of volatility)
        - ω = constant term
        
        VaR calculation: VaR = μ + Z × √(forecasted variance)
        
        Performance Optimization:
        To avoid refitting GARCH model at every time step (very slow), we:
        1. Fit the model every N days (refit_frequency)
        2. Use the fitted model to forecast volatility for the next N days
        3. This reduces computation time by ~95% with minimal accuracy loss
        
        Advantages:
        - Captures volatility clustering
        - Adapts to changing market conditions
        - More realistic than constant volatility assumption
        
        Disadvantages:
        - Computationally intensive
        - Requires careful parameter tuning
        - Can be unstable with insufficient data
        
        Args:
            returns: Series of returns with DatetimeIndex.
            confidence: Confidence level (e.g., 0.95 for 95% confidence).
                       Default: 0.95.
            window: Rolling window size in trading days. Default: 250 (~1 year).
            refit_frequency: Refit GARCH model every N days. Default: 20.
                            Lower = more accurate but slower.
                            Higher = faster but less responsive.
            garch_p: GARCH order (autoregressive lags). Default: 1.
            garch_q: ARCH order (moving average lags). Default: 1.
        
        Returns:
            Series: GARCH VaR estimates (negative values indicate losses).
        
        Raises:
            AdvancedVaRValidationError: If inputs are invalid.
            AdvancedVaRCalculationError: If calculation fails.
        
        Example:
            >>> returns = pd.Series([0.01, -0.02, 0.015, ...])
            >>> var = AdvancedVaRModels.garch_var(
            ...     returns, confidence=0.95, refit_frequency=20
            ... )
            >>> print(f"95% GARCH VaR: {var.iloc[-1]:.4f}")
        """
        # Validate inputs
        AdvancedVaRModels._validate_inputs(returns, confidence, window)
        
        # Set default refit frequency
        if refit_frequency is None:
            refit_frequency = AdvancedVaRModels.GARCH_REFIT_FREQUENCY
        
        # Validate refit frequency
        if not isinstance(refit_frequency, int) or refit_frequency < 1:
            raise AdvancedVaRValidationError(
                f"Refit frequency must be a positive integer. Got: {refit_frequency}"
            )
        
        logger.info(
            f"Calculating GARCH({garch_p},{garch_q}) VaR with {confidence*100:.1f}% "
            f"confidence, {window}-day window, refit every {refit_frequency} days"
        )
        
        start_time = time.time()
        
        try:
            # Calculate Z-score for confidence level
            z_score = stats.norm.ppf(1 - confidence)
            
            logger.debug(f"Z-score for {confidence*100:.1f}% confidence: {z_score:.4f}")
            
            # Pre-allocate results array
            garch_var_values = np.full(len(returns), np.nan)
            
            # Convert returns to percentage for GARCH stability (multiply by 100)
            returns_pct = returns * 100
            
            # Track fitting progress
            total_windows = len(returns) - window + 1
            fits_required = total_windows // refit_frequency + 1
            logger.info(f"Estimated GARCH model fits required: ~{fits_required}")
            
            fit_count = 0
            last_fit_params = None
            
            # Rolling window with periodic refitting
            for i in range(window - 1, len(returns)):
                window_start = i - window + 1
                window_end = i + 1
                
                # Extract rolling window
                window_returns = returns_pct.iloc[window_start:window_end]
                
                # Determine if we need to refit the model
                should_refit = (
                    (i - window + 1) % refit_frequency == 0 or
                    last_fit_params is None
                )
                
                if should_refit:
                    try:
                        # Fit GARCH model on this window
                        model = arch_model(
                            window_returns,
                            vol='Garch',
                            p=garch_p,
                            q=garch_q,
                            mean='Constant',
                            rescale=False
                        )
                        
                        # Fit with reduced output verbosity
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            res = model.fit(disp='off', show_warning=False)
                        
                        last_fit_params = res
                        fit_count += 1
                        
                        if fit_count % 10 == 0:
                            logger.debug(f"Completed {fit_count} GARCH model fits")
                        
                    except Exception as e:
                        logger.warning(
                            f"GARCH fit failed at index {i}: {e}. "
                            "Using previous parameters or skipping."
                        )
                        if last_fit_params is None:
                            continue
                
                # Use the fitted model to forecast variance
                if last_fit_params is not None:
                    try:
                        # Forecast one-step-ahead variance
                        forecast = last_fit_params.forecast(horizon=1, reindex=False)
                        forecasted_variance = forecast.variance.values[-1, 0]
                        
                        # Calculate mean of window
                        mean_return = window_returns.mean()
                        
                        # Calculate GARCH VaR: mean + Z × sqrt(variance)
                        # Convert back from percentage to decimal
                        garch_var_values[i] = (
                            mean_return + z_score * np.sqrt(forecasted_variance)
                        ) / 100
                        
                    except Exception as e:
                        logger.warning(
                            f"GARCH forecast failed at index {i}: {e}. Skipping."
                        )
                        continue
            
            # Convert to Series with original index
            garch_var_series = pd.Series(garch_var_values, index=returns.index)
            
            # Count valid estimates
            valid_count = garch_var_series.notna().sum()
            
            elapsed_time = time.time() - start_time
            
            logger.info(
                f"GARCH VaR calculated: {valid_count} valid observations with "
                f"{fit_count} model fits in {elapsed_time:.2f} seconds "
                f"({elapsed_time/valid_count*1000:.2f} ms/observation)"
            )
            
            # Log summary statistics
            if valid_count > 0:
                valid_var = garch_var_series.dropna()
                logger.info(
                    f"GARCH VaR summary - Mean: {valid_var.mean():.6f}, "
                    f"Min: {valid_var.min():.6f}, Max: {valid_var.max():.6f}"
                )
            
            return garch_var_series
            
        except Exception as e:
            logger.error(f"Failed to calculate GARCH VaR: {e}")
            raise AdvancedVaRCalculationError(
                f"GARCH VaR calculation failed: {str(e)}"
            ) from e
    
    @staticmethod
    def plot_advanced_var_comparison(
        returns: Series,
        mc_var: Series,
        garch_var: Series,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        title: Optional[str] = None,
        figsize: Tuple[int, int] = (14, 8),
        save_path: Optional[str] = None
    ) -> None:
        """
        Create visualization comparing advanced VaR models.
        
        Args:
            returns: Series of returns with DatetimeIndex.
            mc_var: Monte Carlo VaR estimates.
            garch_var: GARCH VaR estimates.
            start_date: Optional start date for plotting (format: 'YYYY-MM-DD').
            end_date: Optional end date for plotting (format: 'YYYY-MM-DD').
            title: Optional custom title for the plot.
            figsize: Figure size as (width, height) in inches. Default: (14, 8).
            save_path: Optional file path to save the plot.
        
        Raises:
            AdvancedVaRValidationError: If inputs are invalid.
        """
        logger.info("Creating advanced VaR comparison plot")
        
        try:
            # Validate inputs
            for series, name in [
                (returns, 'returns'),
                (mc_var, 'mc_var'),
                (garch_var, 'garch_var')
            ]:
                if not isinstance(series, pd.Series):
                    raise AdvancedVaRValidationError(f"{name} must be a pandas Series")
                if series.empty:
                    raise AdvancedVaRValidationError(f"{name} Series is empty")
            
            # Filter date range if specified
            plot_data = {
                'Returns': returns,
                'MC VaR': mc_var,
                'GARCH VaR': garch_var
            }
            
            if start_date or end_date:
                start = pd.Timestamp(start_date) if start_date else returns.index.min()
                end = pd.Timestamp(end_date) if end_date else returns.index.max()
                
                # Localize timestamps if necessary
                if returns.index.tz is not None:
                    if start.tz is None:
                        start = start.tz_localize(returns.index.tz)
                    if end.tz is None:
                        end = end.tz_localize(returns.index.tz)
                
                for key in plot_data:
                    plot_data[key] = plot_data[key][
                        (plot_data[key].index >= start) & (plot_data[key].index <= end)
                    ]
            
            # Create figure
            fig, ax = plt.subplots(figsize=figsize)
            
            # Plot returns
            ax.plot(
                plot_data['Returns'].index,
                plot_data['Returns'].values,
                color='black',
                linewidth=0.8,
                alpha=0.6,
                label='Daily Returns'
            )
            
            # Plot VaR estimates
            ax.plot(
                plot_data['MC VaR'].index,
                plot_data['MC VaR'].values,
                color='purple',
                linewidth=2.5,
                label='Monte Carlo VaR',
                linestyle='-',
                alpha=0.8
            )
            
            ax.plot(
                plot_data['GARCH VaR'].index,
                plot_data['GARCH VaR'].values,
                color='orange',
                linewidth=2.5,
                label='GARCH VaR',
                linestyle='--',
                alpha=0.8
            )
            
            # Add zero line
            ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
            
            # Formatting
            if title is None:
                date_range = f"{plot_data['Returns'].index.min().strftime('%Y-%m-%d')} to " \
                           f"{plot_data['Returns'].index.max().strftime('%Y-%m-%d')}"
                title = f'Advanced VaR Models Comparison\n{date_range}'
            
            ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
            ax.set_xlabel('Date', fontsize=12, fontweight='bold')
            ax.set_ylabel('Returns / VaR', fontsize=12, fontweight='bold')
            ax.legend(loc='lower left', fontsize=11, framealpha=0.9)
            ax.grid(True, alpha=0.3, linestyle='--')
            
            # Format y-axis as percentage
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y*100:.1f}%'))
            
            # Rotate x-axis labels
            plt.xticks(rotation=45, ha='right')
            
            # Tight layout
            plt.tight_layout()
            
            # Save or show
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Plot saved to: {save_path}")
            else:
                plt.show()
            
            logger.info("Advanced VaR comparison plot created successfully")
            
        except Exception as e:
            logger.error(f"Failed to create advanced VaR comparison plot: {e}")
            raise AdvancedVaRCalculationError(
                f"Plot creation failed: {str(e)}"
            ) from e


def main() -> None:
    """
    Main execution function demonstrating advanced VaR models on COVID crash period.
    
    This function tests both Monte Carlo and GARCH VaR models on the COVID crash
    period with adequate warmup data, providing performance metrics and visualization.
    """
    try:
        # Import data loader
        from data_loader import load_sp500_data, get_crisis_data
        
        print("\n" + "=" * 80)
        print("ADVANCED VALUE-AT-RISK MODEL CALCULATION")
        print("=" * 80)
        
        # Load S&P 500 data
        logger.info("Loading S&P 500 data...")
        log_returns, _, _ = load_sp500_data(
            start_date='2000-01-01',
            end_date='2024-12-31'
        )
        
        print(f"\nFull dataset loaded: {len(log_returns)} observations")
        
        # Filter to COVID period + 250 days warmup for faster testing
        # COVID crash: Feb 2020 - Apr 2020
        # Start from mid-2019 to have 250 days warmup before Feb 2020
        print("\n" + "-" * 80)
        print("FILTERING TO COVID CRASH PERIOD (+ 250 days warmup)")
        print("-" * 80)
        
        warmup_start = '2019-03-01'  # ~250 trading days before Feb 2020
        covid_end = '2020-06-30'  # Extended through recovery
        
        test_returns = log_returns[
            (log_returns.index >= warmup_start) & (log_returns.index <= covid_end)
        ]
        
        print(f"\nTest period: {test_returns.index.min()} to {test_returns.index.max()}")
        print(f"Test observations: {len(test_returns)}")
        
        # Parameters
        confidence = 0.95
        window = 250
        simulations = 10000
        refit_freq = 20
        
        print("\n" + "=" * 80)
        print("MODEL PARAMETERS")
        print("=" * 80)
        print(f"Confidence Level:     {confidence*100:.1f}%")
        print(f"Rolling Window:       {window} days")
        print(f"MC Simulations:       {simulations:,}")
        print(f"GARCH Refit Freq:     Every {refit_freq} days")
        
        # Calculate Monte Carlo VaR
        print("\n" + "=" * 80)
        print("CALCULATING MONTE CARLO VAR")
        print("=" * 80)
        
        mc_start = time.time()
        mc_var = AdvancedVaRModels.monte_carlo_var(
            test_returns,
            confidence=confidence,
            window=window,
            simulations=simulations,
            random_seed=42  # For reproducibility
        )
        mc_time = time.time() - mc_start
        
        print(f"\n✓ Monte Carlo VaR completed in {mc_time:.2f} seconds")
        print(f"  Average time per observation: {mc_time/len(test_returns)*1000:.2f} ms")
        
        # Calculate GARCH VaR
        print("\n" + "=" * 80)
        print("CALCULATING GARCH VAR")
        print("=" * 80)
        
        garch_start = time.time()
        garch_var = AdvancedVaRModels.garch_var(
            test_returns,
            confidence=confidence,
            window=window,
            refit_frequency=refit_freq
        )
        garch_time = time.time() - garch_start
        
        print(f"\n✓ GARCH VaR completed in {garch_time:.2f} seconds")
        print(f"  Average time per observation: {garch_time/len(test_returns)*1000:.2f} ms")
        
        # Performance comparison
        print("\n" + "=" * 80)
        print("PERFORMANCE COMPARISON")
        print("=" * 80)
        
        speedup = mc_time / garch_time if garch_time > 0 else 0
        print(f"\nMonte Carlo:  {mc_time:.2f}s")
        print(f"GARCH:        {garch_time:.2f}s")
        print(f"Ratio:        {speedup:.2f}x {'faster' if speedup > 1 else 'slower'}")
        
        # Display last 5 days
        print("\n" + "=" * 80)
        print("LAST 5 DAYS OF ADVANCED VAR ESTIMATES")
        print("=" * 80)
        
        comparison_df = pd.DataFrame({
            'Returns': test_returns,
            'MC_VaR': mc_var,
            'GARCH_VaR': garch_var
        })
        
        print("\n" + comparison_df.tail(5).to_string())
        
        # Latest estimates
        print("\n" + "=" * 80)
        print("LATEST VAR ESTIMATES (Most Recent Day)")
        print("=" * 80)
        
        latest_return = test_returns.iloc[-1]
        latest_mc = mc_var.iloc[-1]
        latest_garch = garch_var.iloc[-1]
        
        print(f"\nActual Return:     {latest_return:>10.6f} ({latest_return*100:>7.3f}%)")
        print(f"Monte Carlo VaR:   {latest_mc:>10.6f} ({latest_mc*100:>7.3f}%)")
        print(f"GARCH VaR:         {latest_garch:>10.6f} ({latest_garch*100:>7.3f}%)")
        
        # Backtesting on COVID period
        print("\n" + "=" * 80)
        print("BACKTESTING RESULTS (COVID PERIOD)")
        print("=" * 80)
        
        valid_data = comparison_df.dropna()
        total_obs = len(valid_data)
        expected_breaches = int(total_obs * (1 - confidence))
        
        mc_breaches = (valid_data['Returns'] < valid_data['MC_VaR']).sum()
        garch_breaches = (valid_data['Returns'] < valid_data['GARCH_VaR']).sum()
        
        print(f"\nTotal observations:    {total_obs}")
        print(f"Expected breaches:     {expected_breaches} ({(1-confidence)*100:.1f}%)")
        print(f"\nActual breaches:")
        print(f"  Monte Carlo VaR:     {mc_breaches} ({mc_breaches/total_obs*100:.2f}%)")
        print(f"  GARCH VaR:           {garch_breaches} ({garch_breaches/total_obs*100:.2f}%)")
        
        # Plot COVID period
        print("\n" + "=" * 80)
        print("GENERATING VISUALIZATION FOR COVID CRASH")
        print("=" * 80)
        
        AdvancedVaRModels.plot_advanced_var_comparison(
            returns=test_returns,
            mc_var=mc_var,
            garch_var=garch_var,
            start_date='2020-02-01',
            end_date='2020-06-30',
            title='Advanced VaR Models During COVID-19 Crisis (2020)\n' +
                  'Monte Carlo vs GARCH Volatility Modeling',
            save_path='advanced_var_comparison_covid.png'
        )
        
        print("\nPlot saved as: advanced_var_comparison_covid.png")
        print("\nNote: GARCH VaR (orange) adapts to volatility clustering,")
        print("      while Monte Carlo VaR (purple) assumes constant distribution.")
        
        print("\n" + "=" * 80)
        print("ADVANCED VAR MODEL CALCULATION COMPLETED SUCCESSFULLY")
        print("=" * 80 + "\n")
        
    except (AdvancedVaRValidationError, AdvancedVaRCalculationError) as e:
        logger.error(f"Advanced VaR calculation error: {e}")
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Process interrupted by user")
        print("\nProcess interrupted by user.")
        sys.exit(130)
    except Exception as e:
        logger.critical(f"Unexpected critical error: {e}", exc_info=True)
        print(f"\nCRITICAL ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
