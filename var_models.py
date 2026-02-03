"""
Value-at-Risk (VaR) Models Implementation for Stress Testing.

This module provides industrial-grade implementations of three standard VaR models:
- Historical VaR (non-parametric approach)
- Parametric VaR (assumes Normal distribution)
- EWMA VaR (RiskMetrics methodology with exponentially weighted volatility)

Author: Principal Software Engineering Team
Version: 1.0.0
License: MIT
"""

import logging
import sys
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas import Series
from scipy import stats

# Configure module-level logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('var_models.log')
    ]
)
logger = logging.getLogger(__name__)


class VaRValidationError(Exception):
    """Raised when VaR model input validation fails."""
    pass


class VaRCalculationError(Exception):
    """Raised when VaR calculation encounters an error."""
    pass


class VaRModels:
    """
    Collection of Value-at-Risk (VaR) calculation methods.
    
    This class provides static methods for calculating VaR using three different
    approaches: Historical, Parametric (Normal), and EWMA (RiskMetrics).
    
    All methods are designed to be production-ready with comprehensive error
    handling, input validation, and edge case management.
    """
    
    # Class constants
    DEFAULT_CONFIDENCE = 0.95
    DEFAULT_WINDOW = 250
    EWMA_LAMBDA = 0.94  # RiskMetrics standard decay factor
    MIN_WINDOW = 30  # Minimum observations for statistical validity
    MAX_CONFIDENCE = 0.9999  # Maximum confidence to prevent numerical issues
    MIN_CONFIDENCE = 0.5  # Minimum confidence (50%)
    
    @staticmethod
    def _validate_inputs(
        returns: Series,
        confidence: float,
        window: int
    ) -> None:
        """
        Validate common inputs for all VaR methods.
        
        Args:
            returns: Series of returns with DatetimeIndex.
            confidence: Confidence level (e.g., 0.95 for 95%).
            window: Rolling window size in days.
        
        Raises:
            VaRValidationError: If inputs are invalid.
        """
        # Validate returns Series
        if not isinstance(returns, pd.Series):
            raise VaRValidationError("Returns must be a pandas Series.")
        
        if returns.empty:
            raise VaRValidationError("Returns Series is empty.")
        
        if not isinstance(returns.index, pd.DatetimeIndex):
            raise VaRValidationError(
                "Returns Series must have a DatetimeIndex. "
                f"Current index type: {type(returns.index)}"
            )
        
        # Check for NaN or infinite values
        if returns.isnull().any():
            nan_count = returns.isnull().sum()
            raise VaRValidationError(
                f"Returns contain {nan_count} NaN values. "
                "Please clean the data before VaR calculation."
            )
        
        if np.isinf(returns).any():
            inf_count = np.isinf(returns).sum()
            raise VaRValidationError(
                f"Returns contain {inf_count} infinite values. "
                "Please clean the data before VaR calculation."
            )
        
        # Validate confidence level
        if not isinstance(confidence, (int, float)):
            raise VaRValidationError(
                f"Confidence must be numeric. Got: {type(confidence)}"
            )
        
        if not (VaRModels.MIN_CONFIDENCE <= confidence <= VaRModels.MAX_CONFIDENCE):
            raise VaRValidationError(
                f"Confidence must be between {VaRModels.MIN_CONFIDENCE} and "
                f"{VaRModels.MAX_CONFIDENCE}. Got: {confidence}"
            )
        
        # Validate window
        if not isinstance(window, int):
            raise VaRValidationError(
                f"Window must be an integer. Got: {type(window)}"
            )
        
        if window < VaRModels.MIN_WINDOW:
            raise VaRValidationError(
                f"Window must be at least {VaRModels.MIN_WINDOW} days "
                f"for statistical validity. Got: {window}"
            )
        
        if window > len(returns):
            raise VaRValidationError(
                f"Window ({window}) exceeds available data length ({len(returns)}). "
                "Reduce window size or provide more data."
            )
    
    @staticmethod
    def historical_var(
        returns: Series,
        confidence: float = DEFAULT_CONFIDENCE,
        window: int = DEFAULT_WINDOW
    ) -> Series:
        """
        Calculate Historical Value-at-Risk using rolling quantile approach.
        
        Historical VaR is a non-parametric method that calculates VaR as the
        quantile of the empirical distribution of returns over a rolling window.
        
        For a 95% confidence level, Historical VaR is the 5th percentile of
        the return distribution (the loss that is exceeded only 5% of the time).
        
        Advantages:
        - No distributional assumptions
        - Captures fat tails and skewness naturally
        
        Disadvantages:
        - Slow to react to changing market conditions
        - Limited by historical data availability
        
        Args:
            returns: Series of returns with DatetimeIndex.
            confidence: Confidence level (e.g., 0.95 for 95% confidence).
                       Default: 0.95.
            window: Rolling window size in trading days. Default: 250 (~1 year).
        
        Returns:
            Series: Historical VaR estimates (negative values indicate losses).
        
        Raises:
            VaRValidationError: If inputs are invalid.
            VaRCalculationError: If calculation fails.
        
        Example:
            >>> returns = pd.Series([0.01, -0.02, 0.015, ...])
            >>> var = VaRModels.historical_var(returns, confidence=0.95, window=250)
            >>> print(f"95% Historical VaR: {var.iloc[-1]:.4f}")
        """
        # Validate inputs
        VaRModels._validate_inputs(returns, confidence, window)
        
        logger.info(
            f"Calculating Historical VaR with {confidence*100:.1f}% confidence "
            f"and {window}-day window"
        )
        
        try:
            # Calculate the quantile level (lower tail for losses)
            quantile_level = 1 - confidence
            
            # Calculate rolling quantile
            # Note: For VaR, we're interested in the left tail (losses)
            historical_var_series = returns.rolling(
                window=window,
                min_periods=window
            ).quantile(quantile_level)
            
            # Count valid (non-NaN) VaR estimates
            valid_count = historical_var_series.notna().sum()
            
            logger.info(
                f"Historical VaR calculated: {valid_count} valid observations "
                f"out of {len(returns)} total"
            )
            
            # Log summary statistics
            if valid_count > 0:
                valid_var = historical_var_series.dropna()
                logger.info(
                    f"Historical VaR summary - Mean: {valid_var.mean():.6f}, "
                    f"Min: {valid_var.min():.6f}, Max: {valid_var.max():.6f}"
                )
            
            return historical_var_series
            
        except Exception as e:
            logger.error(f"Failed to calculate Historical VaR: {e}")
            raise VaRCalculationError(
                f"Historical VaR calculation failed: {str(e)}"
            ) from e
    
    @staticmethod
    def parametric_var(
        returns: Series,
        confidence: float = DEFAULT_CONFIDENCE,
        window: int = DEFAULT_WINDOW
    ) -> Series:
        """
        Calculate Parametric Value-at-Risk assuming Normal distribution.
        
        Parametric VaR (also called Variance-Covariance VaR) assumes returns
        follow a Normal distribution. It calculates VaR using rolling mean and
        standard deviation, combined with the Z-score from the Normal distribution.
        
        Formula: VaR = μ + (Z × σ)
        where:
        - μ = rolling mean of returns
        - σ = rolling standard deviation of returns
        - Z = Z-score at the confidence level (negative for losses)
        
        Advantages:
        - Simple and fast to calculate
        - Well-understood statistical foundation
        
        Disadvantages:
        - Assumes Normal distribution (underestimates tail risk)
        - May not capture extreme events well
        
        Args:
            returns: Series of returns with DatetimeIndex.
            confidence: Confidence level (e.g., 0.95 for 95% confidence).
                       Default: 0.95.
            window: Rolling window size in trading days. Default: 250 (~1 year).
        
        Returns:
            Series: Parametric VaR estimates (negative values indicate losses).
        
        Raises:
            VaRValidationError: If inputs are invalid.
            VaRCalculationError: If calculation fails.
        
        Example:
            >>> returns = pd.Series([0.01, -0.02, 0.015, ...])
            >>> var = VaRModels.parametric_var(returns, confidence=0.95, window=250)
            >>> print(f"95% Parametric VaR: {var.iloc[-1]:.4f}")
        """
        # Validate inputs
        VaRModels._validate_inputs(returns, confidence, window)
        
        logger.info(
            f"Calculating Parametric VaR with {confidence*100:.1f}% confidence "
            f"and {window}-day window"
        )
        
        try:
            # Calculate Z-score for the confidence level
            # For losses (left tail), we want the negative Z-score
            z_score = stats.norm.ppf(1 - confidence)
            
            logger.debug(f"Z-score for {confidence*100:.1f}% confidence: {z_score:.4f}")
            
            # Calculate rolling mean and standard deviation
            rolling_mean = returns.rolling(
                window=window,
                min_periods=window
            ).mean()
            
            rolling_std = returns.rolling(
                window=window,
                min_periods=window
            ).std()
            
            # Calculate Parametric VaR: μ + (Z × σ)
            parametric_var_series = rolling_mean + (z_score * rolling_std)
            
            # Count valid (non-NaN) VaR estimates
            valid_count = parametric_var_series.notna().sum()
            
            logger.info(
                f"Parametric VaR calculated: {valid_count} valid observations "
                f"out of {len(returns)} total"
            )
            
            # Log summary statistics
            if valid_count > 0:
                valid_var = parametric_var_series.dropna()
                logger.info(
                    f"Parametric VaR summary - Mean: {valid_var.mean():.6f}, "
                    f"Min: {valid_var.min():.6f}, Max: {valid_var.max():.6f}"
                )
            
            return parametric_var_series
            
        except Exception as e:
            logger.error(f"Failed to calculate Parametric VaR: {e}")
            raise VaRCalculationError(
                f"Parametric VaR calculation failed: {str(e)}"
            ) from e
    
    @staticmethod
    def ewma_var(
        returns: Series,
        confidence: float = DEFAULT_CONFIDENCE,
        window: int = DEFAULT_WINDOW,
        lambda_decay: Optional[float] = None
    ) -> Series:
        """
        Calculate EWMA Value-at-Risk using RiskMetrics methodology.
        
        EWMA (Exponentially Weighted Moving Average) VaR uses exponentially
        weighted volatility to give more weight to recent observations. This
        makes it more responsive to changing market conditions compared to
        simple rolling standard deviation.
        
        The RiskMetrics standard uses a decay factor (λ) of 0.94, which gives
        approximately 25 days of effective history (half-life).
        
        Formula: VaR = μ + (Z × σ_EWMA)
        where:
        - μ = rolling mean of returns
        - σ_EWMA = EWMA volatility
        - Z = Z-score at the confidence level (negative for losses)
        - α = 1 - λ (smoothing factor for pandas)
        
        Advantages:
        - More responsive to recent volatility changes
        - Reacts faster to market shocks
        - Industry-standard approach (RiskMetrics)
        
        Disadvantages:
        - Still assumes Normal distribution for tail probability
        - Requires calibration of decay factor
        
        Args:
            returns: Series of returns with DatetimeIndex.
            confidence: Confidence level (e.g., 0.95 for 95% confidence).
                       Default: 0.95.
            window: Rolling window size for mean calculation in trading days.
                   Default: 250 (~1 year).
            lambda_decay: Decay factor for EWMA (λ). Default: 0.94 (RiskMetrics).
                         Higher values (closer to 1) = slower decay = longer memory.
        
        Returns:
            Series: EWMA VaR estimates (negative values indicate losses).
        
        Raises:
            VaRValidationError: If inputs are invalid.
            VaRCalculationError: If calculation fails.
        
        Example:
            >>> returns = pd.Series([0.01, -0.02, 0.015, ...])
            >>> var = VaRModels.ewma_var(returns, confidence=0.95, window=250)
            >>> print(f"95% EWMA VaR: {var.iloc[-1]:.4f}")
        """
        # Validate inputs
        VaRModels._validate_inputs(returns, confidence, window)
        
        # Set default lambda if not provided
        if lambda_decay is None:
            lambda_decay = VaRModels.EWMA_LAMBDA
        
        # Validate lambda
        if not isinstance(lambda_decay, (int, float)):
            raise VaRValidationError(
                f"Lambda must be numeric. Got: {type(lambda_decay)}"
            )
        
        if not (0 < lambda_decay < 1):
            raise VaRValidationError(
                f"Lambda must be between 0 and 1. Got: {lambda_decay}"
            )
        
        logger.info(
            f"Calculating EWMA VaR with {confidence*100:.1f}% confidence, "
            f"{window}-day window, and λ={lambda_decay}"
        )
        
        try:
            # Calculate Z-score for the confidence level
            z_score = stats.norm.ppf(1 - confidence)
            
            logger.debug(f"Z-score for {confidence*100:.1f}% confidence: {z_score:.4f}")
            
            # Calculate rolling mean (same as Parametric VaR)
            rolling_mean = returns.rolling(
                window=window,
                min_periods=window
            ).mean()
            
            # Calculate EWMA volatility
            # pandas uses alpha = 1 - lambda for the smoothing parameter
            alpha = 1 - lambda_decay
            
            logger.debug(f"EWMA alpha (smoothing factor): {alpha:.4f}")
            
            # Calculate EWMA standard deviation
            # adjust=False uses the recursive formula (RiskMetrics standard)
            ewma_std = returns.ewm(
                alpha=alpha,
                adjust=False,
                min_periods=window
            ).std()
            
            # Calculate EWMA VaR: μ + (Z × σ_EWMA)
            ewma_var_series = rolling_mean + (z_score * ewma_std)
            
            # Count valid (non-NaN) VaR estimates
            valid_count = ewma_var_series.notna().sum()
            
            logger.info(
                f"EWMA VaR calculated: {valid_count} valid observations "
                f"out of {len(returns)} total"
            )
            
            # Log summary statistics
            if valid_count > 0:
                valid_var = ewma_var_series.dropna()
                logger.info(
                    f"EWMA VaR summary - Mean: {valid_var.mean():.6f}, "
                    f"Min: {valid_var.min():.6f}, Max: {valid_var.max():.6f}"
                )
            
            # Calculate effective half-life for information
            half_life = -np.log(2) / np.log(lambda_decay)
            logger.debug(f"EWMA effective half-life: {half_life:.1f} days")
            
            return ewma_var_series
            
        except Exception as e:
            logger.error(f"Failed to calculate EWMA VaR: {e}")
            raise VaRCalculationError(
                f"EWMA VaR calculation failed: {str(e)}"
            ) from e
    
    @staticmethod
    def plot_var_comparison(
        returns: Series,
        historical_var: Series,
        parametric_var: Series,
        ewma_var: Series,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        title: Optional[str] = None,
        figsize: Tuple[int, int] = (14, 8),
        save_path: Optional[str] = None
    ) -> None:
        """
        Create a comprehensive visualization comparing all three VaR models.
        
        This function generates a professional plot showing returns alongside
        all three VaR estimates, making it easy to compare how each model
        responds to market conditions.
        
        Args:
            returns: Series of returns with DatetimeIndex.
            historical_var: Historical VaR estimates.
            parametric_var: Parametric VaR estimates.
            ewma_var: EWMA VaR estimates.
            start_date: Optional start date for plotting (format: 'YYYY-MM-DD').
            end_date: Optional end date for plotting (format: 'YYYY-MM-DD').
            title: Optional custom title for the plot.
            figsize: Figure size as (width, height) in inches. Default: (14, 8).
            save_path: Optional file path to save the plot. If None, displays only.
        
        Raises:
            VaRValidationError: If inputs are invalid.
        
        Example:
            >>> VaRModels.plot_var_comparison(
            ...     returns, hist_var, param_var, ewma_var,
            ...     start_date='2020-01-01', end_date='2020-12-31',
            ...     title='VaR Models Comparison - 2020 COVID Crisis'
            ... )
        """
        logger.info("Creating VaR comparison plot")
        
        try:
            # Validate inputs
            for series, name in [
                (returns, 'returns'),
                (historical_var, 'historical_var'),
                (parametric_var, 'parametric_var'),
                (ewma_var, 'ewma_var')
            ]:
                if not isinstance(series, pd.Series):
                    raise VaRValidationError(f"{name} must be a pandas Series")
                if series.empty:
                    raise VaRValidationError(f"{name} Series is empty")
            
            # Filter date range if specified
            plot_data = {
                'Returns': returns,
                'Historical VaR': historical_var,
                'Parametric VaR': parametric_var,
                'EWMA VaR': ewma_var
            }
            
            if start_date or end_date:
                start = pd.Timestamp(start_date) if start_date else returns.index.min()
                end = pd.Timestamp(end_date) if end_date else returns.index.max()
                
                # Localize timestamps if necessary
                if returns.index.tz is not None: # type: ignore
                    if start.tz is None:
                        start = start.tz_localize(returns.index.tz) # type: ignore
                    if end.tz is None:
                        end = end.tz_localize(returns.index.tz) # type: ignore
                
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
                plot_data['Historical VaR'].index,
                plot_data['Historical VaR'].values,
                color='blue',
                linewidth=2,
                label='Historical VaR',
                linestyle='-'
            )
            
            ax.plot(
                plot_data['Parametric VaR'].index,
                plot_data['Parametric VaR'].values,
                color='red',
                linewidth=2,
                label='Parametric VaR',
                linestyle='--'
            )
            
            ax.plot(
                plot_data['EWMA VaR'].index,
                plot_data['EWMA VaR'].values,
                color='green',
                linewidth=2,
                label='EWMA VaR',
                linestyle='-.'
            )
            
            # Add zero line
            ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
            
            # Formatting
            if title is None:
                date_range = f"{plot_data['Returns'].index.min().strftime('%Y-%m-%d')} to " \
                           f"{plot_data['Returns'].index.max().strftime('%Y-%m-%d')}"
                title = f'Value-at-Risk Model Comparison\n{date_range}'
            
            ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
            ax.set_xlabel('Date', fontsize=12, fontweight='bold')
            ax.set_ylabel('Returns / VaR', fontsize=12, fontweight='bold')
            ax.legend(loc='lower left', fontsize=10, framealpha=0.9)
            ax.grid(True, alpha=0.3, linestyle='--')
            
            # Format y-axis as percentage
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y*100:.1f}%')) # type: ignore
            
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
            
            logger.info("VaR comparison plot created successfully")
            
        except Exception as e:
            logger.error(f"Failed to create VaR comparison plot: {e}")
            raise VaRCalculationError(
                f"Plot creation failed: {str(e)}"
            ) from e


def main() -> None:
    """
    Main execution function demonstrating VaR models on S&P 500 data.
    
    This function loads historical S&P 500 data and calculates all three
    VaR models, providing comprehensive output and visualization.
    """
    try:
        # Import data loader
        from data_loader import load_sp500_data
        
        print("\n" + "=" * 80)
        print("VALUE-AT-RISK MODEL CALCULATION")
        print("=" * 80)
        
        # Load S&P 500 data
        logger.info("Loading S&P 500 data...")
        log_returns, simple_returns, _ = load_sp500_data(
            start_date='2000-01-01',
            end_date='2024-12-31'
        )
        
        # Use log returns for VaR calculation (more theoretically sound)
        returns = log_returns
        
        print(f"\nData loaded: {len(returns)} observations")
        print(f"Date range: {returns.index.min()} to {returns.index.max()}")
        
        # Calculate all three VaR models
        print("\n" + "-" * 80)
        print("CALCULATING VAR MODELS")
        print("-" * 80)
        
        confidence = 0.95
        window = 250
        
        print(f"\nParameters:")
        print(f"  Confidence Level: {confidence*100:.1f}%")
        print(f"  Rolling Window:   {window} days (~1 year)")
        print(f"  EWMA Lambda:      {VaRModels.EWMA_LAMBDA}")
        
        # Historical VaR
        print("\n[1/3] Calculating Historical VaR...")
        hist_var = VaRModels.historical_var(returns, confidence, window)
        
        # Parametric VaR
        print("[2/3] Calculating Parametric VaR...")
        param_var = VaRModels.parametric_var(returns, confidence, window)
        
        # EWMA VaR
        print("[3/3] Calculating EWMA VaR...")
        ewma_var = VaRModels.ewma_var(returns, confidence, window)
        
        # Display last 5 days
        print("\n" + "=" * 80)
        print("LAST 5 DAYS OF VAR ESTIMATES")
        print("=" * 80)
        
        comparison_df = pd.DataFrame({
            'Returns': returns,
            'Historical_VaR': hist_var,
            'Parametric_VaR': param_var,
            'EWMA_VaR': ewma_var
        })
        
        print("\n" + comparison_df.tail(5).to_string())
        
        # Summary statistics for latest VaR estimates
        print("\n" + "=" * 80)
        print("LATEST VAR ESTIMATES (Most Recent Day)")
        print("=" * 80)
        
        latest_return = returns.iloc[-1]
        latest_hist = hist_var.iloc[-1]
        latest_param = param_var.iloc[-1]
        latest_ewma = ewma_var.iloc[-1]
        
        print(f"\nActual Return:     {latest_return:>10.6f} ({latest_return*100:>7.3f}%)")
        print(f"Historical VaR:    {latest_hist:>10.6f} ({latest_hist*100:>7.3f}%)")
        print(f"Parametric VaR:    {latest_param:>10.6f} ({latest_param*100:>7.3f}%)")
        print(f"EWMA VaR:          {latest_ewma:>10.6f} ({latest_ewma*100:>7.3f}%)")
        
        # Check if actual return breaches VaR
        print("\n" + "-" * 80)
        print("VAR BREACH ANALYSIS (Latest Day)")
        print("-" * 80)
        
        breach_hist = latest_return < latest_hist
        breach_param = latest_return < latest_param
        breach_ewma = latest_return < latest_ewma
        
        print(f"\nHistorical VaR Breach:  {'YES ⚠️' if breach_hist else 'NO ✓'}")
        print(f"Parametric VaR Breach:  {'YES ⚠️' if breach_param else 'NO ✓'}")
        print(f"EWMA VaR Breach:        {'YES ⚠️' if breach_ewma else 'NO ✓'}")
        
        # Backtesting: Count breaches over entire period
        print("\n" + "=" * 80)
        print("BACKTESTING RESULTS (Full Period)")
        print("=" * 80)
        
        valid_data = comparison_df.dropna()
        total_obs = len(valid_data)
        expected_breaches = int(total_obs * (1 - confidence))
        
        hist_breaches = (valid_data['Returns'] < valid_data['Historical_VaR']).sum()
        param_breaches = (valid_data['Returns'] < valid_data['Parametric_VaR']).sum()
        ewma_breaches = (valid_data['Returns'] < valid_data['EWMA_VaR']).sum()
        
        print(f"\nTotal observations:    {total_obs}")
        print(f"Expected breaches:     {expected_breaches} ({(1-confidence)*100:.1f}%)")
        print(f"\nActual breaches:")
        print(f"  Historical VaR:      {hist_breaches} ({hist_breaches/total_obs*100:.2f}%)")
        print(f"  Parametric VaR:      {param_breaches} ({param_breaches/total_obs*100:.2f}%)")
        print(f"  EWMA VaR:            {ewma_breaches} ({ewma_breaches/total_obs*100:.2f}%)")
        
        # Plot 2020 (COVID year) comparison
        print("\n" + "=" * 80)
        print("GENERATING VISUALIZATION FOR 2020 (COVID CRISIS)")
        print("=" * 80)
        
        VaRModels.plot_var_comparison(
            returns=returns,
            historical_var=hist_var,
            parametric_var=param_var,
            ewma_var=ewma_var,
            start_date='2020-01-01',
            end_date='2020-12-31',
            title='VaR Models Comparison During COVID-19 Crisis (2020)\n' +
                  'Comparing Responsiveness to Market Shock',
            save_path='var_comparison_2020.png'
        )
        
        print("\nPlot saved as: var_comparison_2020.png")
        print("\nNote: EWMA VaR (green) adapts fastest to volatility changes,")
        print("      while Historical VaR (blue) is slowest to respond.")
        
        print("\n" + "=" * 80)
        print("VAR MODEL CALCULATION COMPLETED SUCCESSFULLY")
        print("=" * 80 + "\n")
        
    except (VaRValidationError, VaRCalculationError) as e:
        logger.error(f"VaR calculation error: {e}")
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
