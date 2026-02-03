"""
Comprehensive VaR Backtesting Engine.

This module provides a complete backtesting framework for evaluating multiple
Value-at-Risk (VaR) models across full datasets and specific crisis periods.
It calculates breach rates, accuracy metrics, and generates comprehensive reports.

Author: Principal Software Engineering Team
Version: 1.0.0
License: MIT
"""

import logging
import sys
import time
from typing import Dict, Optional

import numpy as np
import pandas as pd
from pandas import DataFrame, Series

# Configure module-level logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('backtest.log')
    ]
)
logger = logging.getLogger(__name__)


class BacktestValidationError(Exception):
    """Raised when backtesting input validation fails."""
    pass


class BacktestCalculationError(Exception):
    """Raised when backtesting calculation encounters an error."""
    pass


class VaRBacktester:
    """
    Comprehensive VaR backtesting framework for model evaluation.
    
    This class provides methods to:
    - Run all VaR models on a dataset
    - Analyze breach rates across different time periods
    - Generate comprehensive performance reports
    - Compare model performance across crisis periods
    
    The backtesting framework evaluates 5 VaR models:
    1. Historical VaR (non-parametric)
    2. Parametric VaR (Normal distribution)
    3. EWMA VaR (RiskMetrics)
    4. Monte Carlo VaR (simulation-based)
    5. GARCH VaR (conditional heteroskedasticity)
    """
    
    # Expected breach rate for 95% confidence
    EXPECTED_BREACH_RATE = 0.05
    
    def __init__(
        self,
        confidence: float = 0.95,
        window: int = 250,
        mc_simulations: int = 10000,
        garch_refit_frequency: int = 20
    ):
        """
        Initialize the VaR backtester with model parameters.
        
        Args:
            confidence: Confidence level for all models. Default: 0.95 (95%).
            window: Rolling window size in trading days. Default: 250 (~1 year).
            mc_simulations: Number of Monte Carlo simulations. Default: 10,000.
            garch_refit_frequency: GARCH model refit frequency. Default: 20 days.
        """
        self.confidence = confidence
        self.window = window
        self.mc_simulations = mc_simulations
        self.garch_refit_frequency = garch_refit_frequency
        
        logger.info(
            f"VaRBacktester initialized with confidence={confidence*100:.1f}%, "
            f"window={window}, mc_sims={mc_simulations:,}, "
            f"garch_refit={garch_refit_frequency}"
        )
    
    def run_full_backtest(
        self,
        returns: Series,
        include_advanced: bool = True
    ) -> DataFrame:
        """
        Calculate all VaR models for the entire dataset.
        
        This method runs all 5 VaR models on the provided returns series and
        combines the results into a single DataFrame for comprehensive analysis.
        
        Standard Models (fast):
        1. Historical VaR - non-parametric quantile approach
        2. Parametric VaR - assumes Normal distribution
        3. EWMA VaR - exponentially weighted volatility (RiskMetrics)
        
        Advanced Models (slower):
        4. Monte Carlo VaR - simulation-based approach
        5. GARCH VaR - conditional heteroskedasticity modeling
        
        Args:
            returns: Series of returns with DatetimeIndex.
            include_advanced: Whether to include computationally intensive
                            advanced models (MC and GARCH). Default: True.
                            Set to False for faster testing.
        
        Returns:
            DataFrame: Combined results with columns:
                - Returns: Original return series
                - Historical_VaR: Historical VaR estimates
                - Parametric_VaR: Parametric VaR estimates
                - EWMA_VaR: EWMA VaR estimates
                - MC_VaR: Monte Carlo VaR estimates (if include_advanced=True)
                - GARCH_VaR: GARCH VaR estimates (if include_advanced=True)
        
        Raises:
            BacktestValidationError: If inputs are invalid.
            BacktestCalculationError: If VaR calculation fails.
        
        Example:
            >>> backtester = VaRBacktester()
            >>> results = backtester.run_full_backtest(returns)
            >>> print(results.head())
        """
        # Validate inputs
        if not isinstance(returns, pd.Series):
            raise BacktestValidationError("Returns must be a pandas Series.")
        
        if returns.empty:
            raise BacktestValidationError("Returns Series is empty.")
        
        if not isinstance(returns.index, pd.DatetimeIndex):
            raise BacktestValidationError(
                "Returns Series must have a DatetimeIndex."
            )
        
        logger.info(
            f"Starting full backtest on {len(returns)} observations "
            f"(include_advanced={include_advanced})"
        )
        
        start_time = time.time()
        
        try:
            # Import VaR model classes
            from var_models import VaRModels
            from advanced_var_models import AdvancedVaRModels
            
            # Initialize results DataFrame with returns
            results = pd.DataFrame({'Returns': returns})
            
            # Calculate Standard VaR Models
            logger.info("=" * 80)
            logger.info("CALCULATING STANDARD VAR MODELS")
            logger.info("=" * 80)
            
            # Historical VaR
            logger.info("[1/5] Calculating Historical VaR...")
            hist_start = time.time()
            results['Historical_VaR'] = VaRModels.historical_var(
                returns, self.confidence, self.window
            )
            hist_time = time.time() - hist_start
            logger.info(f"  ✓ Completed in {hist_time:.2f}s")
            
            # Parametric VaR
            logger.info("[2/5] Calculating Parametric VaR...")
            param_start = time.time()
            results['Parametric_VaR'] = VaRModels.parametric_var(
                returns, self.confidence, self.window
            )
            param_time = time.time() - param_start
            logger.info(f"  ✓ Completed in {param_time:.2f}s")
            
            # EWMA VaR
            logger.info("[3/5] Calculating EWMA VaR...")
            ewma_start = time.time()
            results['EWMA_VaR'] = VaRModels.ewma_var(
                returns, self.confidence, self.window
            )
            ewma_time = time.time() - ewma_start
            logger.info(f"  ✓ Completed in {ewma_time:.2f}s")
            
            # Calculate Advanced VaR Models (if requested)
            if include_advanced:
                logger.info("")
                logger.info("=" * 80)
                logger.info("CALCULATING ADVANCED VAR MODELS")
                logger.info("=" * 80)
                
                # Monte Carlo VaR
                logger.info("[4/5] Calculating Monte Carlo VaR...")
                mc_start = time.time()
                results['MC_VaR'] = AdvancedVaRModels.monte_carlo_var(
                    returns,
                    confidence=self.confidence,
                    window=self.window,
                    simulations=self.mc_simulations,
                    random_seed=42  # For reproducibility
                )
                mc_time = time.time() - mc_start
                logger.info(f"  ✓ Completed in {mc_time:.2f}s")
                
                # GARCH VaR
                logger.info("[5/5] Calculating GARCH VaR...")
                garch_start = time.time()
                results['GARCH_VaR'] = AdvancedVaRModels.garch_var(
                    returns,
                    confidence=self.confidence,
                    window=self.window,
                    refit_frequency=self.garch_refit_frequency
                )
                garch_time = time.time() - garch_start
                logger.info(f"  ✓ Completed in {garch_time:.2f}s")
            
            total_time = time.time() - start_time
            
            logger.info("")
            logger.info("=" * 80)
            logger.info("BACKTEST SUMMARY")
            logger.info("=" * 80)
            logger.info(f"Total observations:     {len(returns)}")
            logger.info(f"Valid VaR estimates:    {results.notna().sum(axis=1).iloc[-1]}")
            logger.info(f"Total execution time:   {total_time:.2f}s")
            
            # Log timing breakdown
            logger.info("")
            logger.info("Timing breakdown:")
            logger.info(f"  Historical VaR:   {hist_time:>8.2f}s")
            logger.info(f"  Parametric VaR:   {param_time:>8.2f}s")
            logger.info(f"  EWMA VaR:         {ewma_time:>8.2f}s")
            if include_advanced:
                logger.info(f"  Monte Carlo VaR:  {mc_time:>8.2f}s")
                logger.info(f"  GARCH VaR:        {garch_time:>8.2f}s")
            
            return results
            
        except Exception as e:
            logger.error(f"Full backtest failed: {e}")
            raise BacktestCalculationError(
                f"Full backtest calculation failed: {str(e)}"
            ) from e
    
    def analyze_breaches(
        self,
        results_df: DataFrame,
        crisis_definitions: Dict[str, Dict[str, str]]
    ) -> DataFrame:
        """
        Analyze VaR breach rates across different crisis periods.
        
        This method calculates breach statistics for each VaR model across
        specified crisis periods. A breach occurs when the actual return is
        worse (more negative) than the VaR estimate.
        
        For a 95% confidence VaR, we expect breaches 5% of the time under
        normal conditions. Higher breach rates indicate the model is too
        optimistic (underestimates risk), while lower rates indicate the
        model is too conservative (overestimates risk).
        
        Args:
            results_df: DataFrame from run_full_backtest() containing Returns
                       and VaR estimates for all models.
            crisis_definitions: Dictionary mapping crisis names to date ranges.
                              Expected format: {
                                  'Crisis_Name': {
                                      'start': 'YYYY-MM-DD',
                                      'end': 'YYYY-MM-DD'
                                  }
                              }
        
        Returns:
            DataFrame: Breach analysis summary with:
                - Index: Crisis period names
                - Columns: Breach rates (%) for each VaR model
                - Additional columns: Observations count, Expected breach rate
        
        Raises:
            BacktestValidationError: If inputs are invalid.
            BacktestCalculationError: If analysis fails.
        
        Example:
            >>> from data_loader import CRISIS_PERIODS
            >>> breach_analysis = backtester.analyze_breaches(
            ...     results_df, CRISIS_PERIODS
            ... )
            >>> print(breach_analysis)
        """
        # Validate inputs
        if not isinstance(results_df, pd.DataFrame):
            raise BacktestValidationError("results_df must be a pandas DataFrame.")
        
        if results_df.empty:
            raise BacktestValidationError("results_df is empty.")
        
        if 'Returns' not in results_df.columns:
            raise BacktestValidationError(
                "results_df must contain 'Returns' column."
            )
        
        if not isinstance(crisis_definitions, dict):
            raise BacktestValidationError(
                "crisis_definitions must be a dictionary."
            )
        
        logger.info(
            f"Analyzing breaches across {len(crisis_definitions)} crisis periods"
        )
        
        try:
            # Get VaR model columns (exclude 'Returns')
            var_columns = [col for col in results_df.columns if col != 'Returns']
            
            if not var_columns:
                raise BacktestValidationError(
                    "No VaR columns found in results_df. "
                    "Expected columns like 'Historical_VaR', 'Parametric_VaR', etc."
                )
            
            logger.info(f"Analyzing {len(var_columns)} VaR models: {var_columns}")
            
            # Initialize results storage
            breach_results = []
            
            # Analyze each crisis period
            for crisis_name, crisis_info in crisis_definitions.items():
                logger.info(f"\nAnalyzing crisis: {crisis_name}")
                
                # Extract date range
                start_date = crisis_info['start']
                end_date = crisis_info['end']
                
                # Convert to Timestamp and handle timezone
                start_ts = pd.Timestamp(start_date)
                end_ts = pd.Timestamp(end_date)
                
                if results_df.index.tz is not None: # type: ignore
                    if start_ts.tz is None:
                        start_ts = start_ts.tz_localize(results_df.index.tz) # type: ignore
                    if end_ts.tz is None:
                        end_ts = end_ts.tz_localize(results_df.index.tz) # type: ignore
                
                # Filter data for this crisis period
                crisis_mask = (
                    (results_df.index >= start_ts) & 
                    (results_df.index <= end_ts)
                )
                crisis_data = results_df[crisis_mask]
                
                if crisis_data.empty:
                    logger.warning(
                        f"No data found for {crisis_name} "
                        f"({start_date} to {end_date}). Skipping."
                    )
                    continue
                
                # Remove rows with NaN values in any VaR column
                valid_data = crisis_data.dropna()
                
                if valid_data.empty:
                    logger.warning(
                        f"No valid VaR estimates for {crisis_name}. Skipping."
                    )
                    continue
                
                total_obs = len(valid_data)
                
                logger.info(
                    f"  Period: {start_date} to {end_date}"
                )
                logger.info(f"  Valid observations: {total_obs}")
                
                # Calculate breaches for each model
                crisis_result = {
                    'Crisis': crisis_name,
                    'Start_Date': start_date,
                    'End_Date': end_date,
                    'Observations': total_obs,
                    'Expected_Breaches': int(total_obs * self.EXPECTED_BREACH_RATE),
                    'Expected_Rate_%': self.EXPECTED_BREACH_RATE * 100
                }
                
                for var_col in var_columns:
                    if var_col in valid_data.columns:
                        # Count breaches: Return < VaR (actual loss exceeds VaR)
                        breaches = (valid_data['Returns'] < valid_data[var_col]).sum()
                        breach_rate = (breaches / total_obs) * 100
                        
                        # Store both count and rate
                        model_name = var_col.replace('_VaR', '').replace('_', ' ')
                        crisis_result[f'{model_name}_Breaches'] = breaches
                        crisis_result[f'{model_name}_Rate_%'] = breach_rate
                        
                        logger.info(
                            f"  {model_name:20s}: {breaches:3d} breaches "
                            f"({breach_rate:5.2f}%)"
                        )
                
                breach_results.append(crisis_result)
            
            # Convert to DataFrame
            if not breach_results:
                logger.warning("No valid breach analysis results. Returning empty DataFrame.")
                return pd.DataFrame()
            
            breach_df = pd.DataFrame(breach_results)
            
            # Set Crisis as index for cleaner output
            if 'Crisis' in breach_df.columns:
                breach_df = breach_df.set_index('Crisis')
            
            logger.info(
                f"\nBreach analysis completed for {len(breach_df)} crisis periods"
            )
            
            return breach_df
            
        except Exception as e:
            logger.error(f"Breach analysis failed: {e}")
            raise BacktestCalculationError(
                f"Breach analysis calculation failed: {str(e)}"
            ) from e
    
    def calculate_full_period_stats(
        self,
        results_df: DataFrame
    ) -> DataFrame:
        """
        Calculate breach statistics for the full time period.
        
        Args:
            results_df: DataFrame from run_full_backtest().
        
        Returns:
            DataFrame: Summary statistics for the full period.
        """
        logger.info("Calculating full period statistics")
        
        try:
            # Get VaR model columns
            var_columns = [col for col in results_df.columns if col != 'Returns']
            
            # Remove rows with NaN values
            valid_data = results_df.dropna()
            total_obs = len(valid_data)
            
            if total_obs == 0:
                logger.warning("No valid data for full period statistics.")
                return pd.DataFrame()
            
            stats = {
                'Period': 'Full Dataset',
                'Start_Date': valid_data.index.min().strftime('%Y-%m-%d'),
                'End_Date': valid_data.index.max().strftime('%Y-%m-%d'),
                'Observations': total_obs,
                'Expected_Breaches': int(total_obs * self.EXPECTED_BREACH_RATE),
                'Expected_Rate_%': self.EXPECTED_BREACH_RATE * 100
            }
            
            for var_col in var_columns:
                breaches = (valid_data['Returns'] < valid_data[var_col]).sum()
                breach_rate = (breaches / total_obs) * 100
                
                model_name = var_col.replace('_VaR', '').replace('_', ' ')
                stats[f'{model_name}_Breaches'] = breaches
                stats[f'{model_name}_Rate_%'] = breach_rate
            
            return pd.DataFrame([stats]).set_index('Period')
            
        except Exception as e:
            logger.error(f"Full period statistics calculation failed: {e}")
            raise BacktestCalculationError(
                f"Full period statistics failed: {str(e)}"
            ) from e


def format_breach_table(
    breach_df: DataFrame,
    show_counts: bool = True,
    show_rates: bool = True
) -> None:
    """
    Print beautifully formatted breach analysis tables.
    
    Args:
        breach_df: DataFrame from analyze_breaches().
        show_counts: Whether to show breach counts table. Default: True.
        show_rates: Whether to show breach rates table. Default: True.
    """
    if breach_df.empty:
        print("\nNo breach data to display.")
        return
    
    # Extract breach count columns
    count_cols = [col for col in breach_df.columns if col.endswith('_Breaches')]
    rate_cols = [col for col in breach_df.columns if col.endswith('_Rate_%')]
    
    if show_counts and count_cols:
        print("\n" + "=" * 100)
        print("BREACH COUNTS BY CRISIS PERIOD")
        print("=" * 100)
        
        # Select relevant columns
        display_cols = ['Observations', 'Expected_Breaches'] + count_cols
        display_cols = [col for col in display_cols if col in breach_df.columns]
        
        counts_df = breach_df[display_cols].copy()
        
        # Rename columns for cleaner display
        counts_df.columns = counts_df.columns.str.replace('_Breaches', '').str.replace('_', ' ')
        
        print("\n" + counts_df.to_string())
        print("\n" + "=" * 100)
    
    if show_rates and rate_cols:
        print("\n" + "=" * 100)
        print("BREACH RATES (%) BY CRISIS PERIOD")
        print("=" * 100)
        
        # Select relevant columns
        display_cols = ['Observations', 'Expected_Rate_%'] + rate_cols
        display_cols = [col for col in display_cols if col in breach_df.columns]
        
        rates_df = breach_df[display_cols].copy()
        
        # Rename columns for cleaner display
        rates_df.columns = rates_df.columns.str.replace('_Rate_%', '').str.replace('_', ' ')
        
        # Format percentages (handle both numeric and Series types)
        for col in rates_df.columns:
            if col != 'Observations':
                if pd.api.types.is_numeric_dtype(rates_df[col]):
                    rates_df[col] = rates_df[col].apply(lambda x: f"{float(x):.2f}%")
        
        print("\n" + rates_df.to_string())
        print("\n" + "=" * 100)


def main() -> None:
    """
    Main execution function for comprehensive VaR backtesting.
    
    This function:
    1. Loads full S&P 500 historical data
    2. Runs all 5 VaR models on the complete dataset
    3. Saves results to CSV for future analysis
    4. Analyzes breach rates across crisis periods
    5. Generates comprehensive formatted reports
    """
    try:
        # Import data loader
        from data_loader import load_sp500_data, CRISIS_PERIODS
        
        print("\n" + "=" * 100)
        print("COMPREHENSIVE VAR BACKTESTING ENGINE")
        print("=" * 100)
        
        # Load S&P 500 data
        print("\n[Step 1/5] Loading S&P 500 data...")
        log_returns, _, _ = load_sp500_data(
            start_date='2000-01-01',
            end_date='2024-12-31'
        )
        
        print(f"✓ Loaded {len(log_returns)} observations")
        print(f"  Date range: {log_returns.index.min()} to {log_returns.index.max()}")
        
        # Initialize backtester
        print("\n[Step 2/5] Initializing VaR backtester...")
        backtester = VaRBacktester(
            confidence=0.95,
            window=250,
            mc_simulations=10000,
            garch_refit_frequency=20
        )
        print("✓ Backtester initialized")
        
        # Run full backtest
        print("\n[Step 3/5] Running full backtest on all models...")
        print("=" * 100)
        print("This may take several minutes for advanced models on 6000+ observations...")
        print("=" * 100)
        
        backtest_start = time.time()
        results_df = backtester.run_full_backtest(
            log_returns,
            include_advanced=True
        )
        backtest_time = time.time() - backtest_start
        
        print(f"\n✓ Full backtest completed in {backtest_time:.2f} seconds")
        print(f"  ({backtest_time/60:.2f} minutes)")
        
        # Save results to CSV
        print("\n[Step 4/5] Saving results to CSV...")
        output_file = 'var_results_full.csv'
        results_df.to_csv(output_file)
        file_size_mb = results_df.memory_usage(deep=True).sum() / (1024 * 1024)
        print(f"✓ Results saved to: {output_file}")
        print(f"  File size: {file_size_mb:.2f} MB")
        print(f"  Rows: {len(results_df):,}, Columns: {len(results_df.columns)}")
        
        # Analyze breaches for crisis periods
        print("\n[Step 5/5] Analyzing breach rates across crisis periods...")
        breach_analysis = backtester.analyze_breaches(results_df, CRISIS_PERIODS)
        
        # Also calculate full period stats
        full_period_stats = backtester.calculate_full_period_stats(results_df)
        
        # Combine full period with crisis analysis
        if not full_period_stats.empty and not breach_analysis.empty:
            combined_analysis = pd.concat([full_period_stats, breach_analysis])
        elif not full_period_stats.empty:
            combined_analysis = full_period_stats
        else:
            combined_analysis = breach_analysis
        
        # Display formatted tables
        print("\n" + "=" * 100)
        print("BACKTEST RESULTS SUMMARY")
        print("=" * 100)
        
        format_breach_table(combined_analysis, show_counts=True, show_rates=True)
        
        # Key insights
        print("\n" + "=" * 100)
        print("KEY INSIGHTS")
        print("=" * 100)
        
        if not combined_analysis.empty:
            # Find best and worst performing models
            rate_cols = [col for col in combined_analysis.columns if col.endswith('_Rate_%')]
            
            if rate_cols and 'Expected_Rate_%' in combined_analysis.columns:
                print("\nModel Performance vs Expected (5.00%):")
                print("-" * 100)
                
                for crisis in combined_analysis.index:
                    expected = combined_analysis.loc[crisis, 'Expected_Rate_%']
                    print(f"\n{crisis}:")
                    
                    for rate_col in rate_cols:
                        if rate_col != 'Expected_Rate_%':
                            model_name = rate_col.replace('_Rate_%', '').replace('_', ' ')
                            actual_rate = combined_analysis.loc[crisis, rate_col]
                            
                            if isinstance(actual_rate, str):
                                actual_rate = float(actual_rate.rstrip('%'))
                            
                            diff = actual_rate - expected
                            status = "✓ Good" if abs(diff) < 2.0 else "⚠ Deviation" # type: ignore
                            
                            print(f"  {model_name:20s}: {actual_rate:6.2f}% "
                                  f"(diff: {diff:+5.2f}%) {status}")
        
        print("\n" + "=" * 100)
        print("BACKTESTING COMPLETED SUCCESSFULLY")
        print("=" * 100)
        
        print("\nNext steps:")
        print("  1. Review var_results_full.csv for detailed VaR estimates")
        print("  2. Use the saved results for plotting and further analysis")
        print("  3. Compare model performance across different market conditions")
        print("  4. Identify which models best capture tail risk during crises")
        
    except (BacktestValidationError, BacktestCalculationError) as e:
        logger.error(f"Backtesting error: {e}")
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
