"""
Market Data Loader Module for VaR Stress Testing.

This module provides robust functionality for fetching, processing, and analyzing
historical market data with a focus on crisis period analysis for Value-at-Risk (VaR)
stress testing applications.

Author: Principal Software Engineering Team
Version: 1.0.0
License: MIT
"""

import logging
import sys
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf  # type: ignore
from pandas import DataFrame, Series

# Configure module-level logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('data_loader.log')
    ]
)
logger = logging.getLogger(__name__)


class DataValidationError(Exception):
    """Raised when data validation fails."""
    pass


class DataFetchError(Exception):
    """Raised when data fetching from external source fails."""
    pass


class CrisisDataError(Exception):
    """Raised when crisis period data extraction fails."""
    pass


# Crisis periods defined as immutable constants
CRISIS_PERIODS: Dict[str, Dict[str, str]] = {
    '2008_Financial_Crisis': {
        'start': '2008-09-01',
        'end': '2008-12-31',
        'description': 'Global Financial Crisis (Lehman Brothers collapse)'
    },
    'COVID_Crash': {
        'start': '2020-02-01',
        'end': '2020-04-30',
        'description': 'COVID-19 Market Crash'
    },
    '2022_Crash': {
        'start': '2022-01-01',
        'end': '2022-10-31',
        'description': 'Tech Selloff and Rate Hike Crash'
    },
    'SVB_Crisis': {
        'start': '2023-03-01',
        'end': '2023-03-31',
        'description': 'Silicon Valley Bank Collapse'
    }
}


def validate_date_format(date_str: str) -> datetime:
    """
    Validate and parse date string in ISO format.

    Args:
        date_str: Date string in 'YYYY-MM-DD' format.

    Returns:
        datetime: Parsed datetime object.

    Raises:
        DataValidationError: If date format is invalid.
    """
    try:
        return datetime.strptime(date_str, '%Y-%m-%d')
    except ValueError as e:
        logger.error(f"Invalid date format: {date_str}. Expected 'YYYY-MM-DD'.")
        raise DataValidationError(
            f"Date '{date_str}' must be in 'YYYY-MM-DD' format."
        ) from e


def validate_date_range(start_date: str, end_date: str) -> None:
    """
    Validate that start date is before end date.

    Args:
        start_date: Start date string in 'YYYY-MM-DD' format.
        end_date: End date string in 'YYYY-MM-DD' format.

    Raises:
        DataValidationError: If start date is not before end date.
    """
    start_dt = validate_date_format(start_date)
    end_dt = validate_date_format(end_date)
    
    if start_dt >= end_dt:
        logger.error(f"Invalid date range: {start_date} to {end_date}")
        raise DataValidationError(
            f"Start date ({start_date}) must be before end date ({end_date})."
        )


def fetch_market_data(
    ticker: str,
    start_date: str,
    end_date: str,
    retry_count: int = 3,
    timeout: int = 30
) -> DataFrame: # type: ignore
    """
    Fetch historical market data from Yahoo Finance with retry logic.

    This function implements exponential backoff retry logic to handle
    transient network failures and API rate limits.

    Args:
        ticker: Stock ticker symbol (e.g., '^GSPC' for S&P 500).
        start_date: Start date in 'YYYY-MM-DD' format.
        end_date: End date in 'YYYY-MM-DD' format.
        retry_count: Number of retry attempts for failed requests.
        timeout: Request timeout in seconds.

    Returns:
        DataFrame: Historical OHLCV data with DatetimeIndex.

    Raises:
        DataValidationError: If input parameters are invalid.
        DataFetchError: If data fetching fails after all retries.
    """
    # Input validation
    if not ticker or not ticker.strip():
        raise DataValidationError("Ticker symbol must be a non-empty string.")
    
    validate_date_range(start_date, end_date)
    
    if retry_count < 1:
        raise DataValidationError("Retry count must be at least 1.")
    
    if timeout < 1:
        raise DataValidationError("Timeout must be at least 1 second.")
    
    logger.info(
        f"Fetching data for {ticker} from {start_date} to {end_date}"
    )
    
    # Retry loop with exponential backoff
    for attempt in range(retry_count):
        try:
            ticker_obj = yf.Ticker(ticker)
            data = ticker_obj.history(
                start=start_date,
                end=end_date,
                interval='1d',
                auto_adjust=True,
                timeout=timeout
            )
            
            # Validate fetched data
            if data is None or data.empty:
                raise DataFetchError(
                    f"No data returned for ticker {ticker} in date range "
                    f"{start_date} to {end_date}. Verify ticker symbol and date range."
                )
            
            if len(data) < 10:
                logger.warning(
                    f"Only {len(data)} data points fetched. "
                    "This may be insufficient for analysis."
                )
            
            logger.info(f"Successfully fetched {len(data)} data points for {ticker}")
            return data
            
        except (ConnectionError, TimeoutError) as e:
            wait_time = 2 ** attempt  # Exponential backoff
            logger.warning(
                f"Network error on attempt {attempt + 1}/{retry_count}: {e}. "
                f"Retrying in {wait_time} seconds..."
            )
            if attempt < retry_count - 1:
                import time
                time.sleep(wait_time)
            else:
                raise DataFetchError(
                    f"Failed to fetch data after {retry_count} attempts due to "
                    f"network errors: {e}"
                ) from e
        
        except Exception as e:
            logger.error(f"Unexpected error fetching data: {e}")
            raise DataFetchError(
                f"Failed to fetch data for {ticker}: {str(e)}"
            ) from e


def calculate_returns(price_data: DataFrame) -> Tuple[Series, Series]:
    """
    Calculate log returns and simple percentage returns from price data.

    Log returns are calculated as: ln(P_t / P_{t-1})
    Simple returns are calculated as: (P_t - P_{t-1}) / P_{t-1}

    Args:
        price_data: DataFrame with 'Close' column containing price series.

    Returns:
        Tuple containing:
            - Series: Log returns with NaN values dropped.
            - Series: Simple percentage returns with NaN values dropped.

    Raises:
        DataValidationError: If input data is invalid or 'Close' column is missing.
    """
    # Input validation
    if price_data is None:
        raise DataValidationError("Input must be a pandas DataFrame.")
    
    if price_data.empty:
        raise DataValidationError("Input DataFrame is empty.")
    
    if 'Close' not in price_data.columns:
        raise DataValidationError(
            f"DataFrame must contain 'Close' column. "
            f"Available columns: {list(price_data.columns)}"
        )
    
    close_prices = price_data['Close']
    
    # Validate price data
    if close_prices.isnull().all():
        raise DataValidationError("All 'Close' prices are null.")
    
    if (close_prices <= 0).any():
        invalid_count = (close_prices <= 0).sum()
        logger.warning(
            f"Found {invalid_count} non-positive prices. "
            "These will result in invalid log returns."
        )
    
    # Calculate log returns
    try:
        log_returns = np.log(close_prices / close_prices.shift(1))
    except Exception as e:
        logger.error(f"Failed to calculate log returns: {e}")
        raise DataValidationError(
            f"Error calculating log returns: {str(e)}"
        ) from e
    
    # Calculate simple percentage returns
    try:
        simple_returns = close_prices.pct_change()
    except Exception as e:
        logger.error(f"Failed to calculate simple returns: {e}")
        raise DataValidationError(
            f"Error calculating simple returns: {str(e)}"
        ) from e
    
    # Drop NaN values
    log_returns_clean = log_returns.dropna()
    simple_returns_clean = simple_returns.dropna()
    
    # Validate that we have sufficient data after dropping NaN
    if len(log_returns_clean) == 0:
        raise DataValidationError(
            "All log returns are NaN. Check input price data quality."
        )
    
    logger.info(
        f"Calculated returns: {len(log_returns_clean)} valid observations "
        f"(dropped {len(log_returns) - len(log_returns_clean)} NaN values)"
    )
    
    # Check for infinite values
    if np.isinf(log_returns_clean).any():
        inf_count = np.isinf(log_returns_clean).sum()
        logger.error(f"Found {inf_count} infinite log returns.")
        raise DataValidationError(
            f"Log returns contain {inf_count} infinite values. "
            "This indicates zero or negative prices in the data."
        )
    
    return log_returns_clean, simple_returns_clean


def get_crisis_data(
    returns: Series,
    crisis_name: str,
    crisis_periods: Optional[Dict[str, Dict[str, str]]] = None
) -> Series:
    """
    Extract returns data for a specific crisis period.

    Args:
        returns: Series of returns with DatetimeIndex.
        crisis_name: Name of the crisis period (must exist in crisis_periods dict).
        crisis_periods: Dictionary mapping crisis names to date ranges.
                       If None, uses default CRISIS_PERIODS.

    Returns:
        Series: Subset of returns for the specified crisis period.

    Raises:
        DataValidationError: If inputs are invalid.
        CrisisDataError: If crisis period data extraction fails.
    """
    # Use default crisis periods if none provided
    if crisis_periods is None:
        crisis_periods = CRISIS_PERIODS
    
    # Input validation
    if returns is None:
        raise DataValidationError("Returns must be a pandas Series.")
    
    if returns.empty:
        raise DataValidationError("Returns Series is empty.")
    
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise DataValidationError(
            "Returns Series must have a DatetimeIndex. "
            f"Current index type: {type(returns.index)}"
        )
    
    if not crisis_name or not crisis_name.strip():
        raise DataValidationError("Crisis name must be a non-empty string.")
    
    # Check if crisis name exists
    if crisis_name not in crisis_periods:
        available_crises = ', '.join(crisis_periods.keys())
        logger.error(f"Unknown crisis name: {crisis_name}")
        raise CrisisDataError(
            f"Crisis '{crisis_name}' not found. "
            f"Available crises: {available_crises}"
        )
    
    # Extract date range for the crisis
    try:
        crisis_info = crisis_periods[crisis_name]
        start_date = crisis_info['start']
        end_date = crisis_info['end']
    except KeyError as e:
        raise CrisisDataError(
            f"Crisis period '{crisis_name}' is missing required date fields: {e}"
        ) from e
    
    # Validate date formats
    validate_date_range(start_date, end_date)
    
    # Filter data for crisis period
    try:
        # Localize timestamps to match the timezone of the returns index
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)
        
        # If returns index has timezone info, localize our timestamps
        if returns.index.tz is not None:
            start_ts = start_ts.tz_localize(returns.index.tz)
            end_ts = end_ts.tz_localize(returns.index.tz)
        
        crisis_mask = (returns.index >= start_ts) & (returns.index <= end_ts)
        crisis_data = returns[crisis_mask]
    except Exception as e:
        logger.error(f"Failed to filter crisis data: {e}")
        raise CrisisDataError(
            f"Error filtering data for crisis '{crisis_name}': {str(e)}"
        ) from e
    
    # Validate that we found data
    if crisis_data.empty:
        logger.warning(
            f"No data found for crisis '{crisis_name}' "
            f"(period: {start_date} to {end_date}). "
            f"Returns data spans {returns.index.min()} to {returns.index.max()}."
        )
        raise CrisisDataError(
            f"No data available for crisis '{crisis_name}' in the specified period. "
            f"Verify that your data range includes {start_date} to {end_date}."
        )
    
    logger.info(
        f"Extracted {len(crisis_data)} observations for {crisis_name} "
        f"({start_date} to {end_date})"
    )
    
    return crisis_data


def load_sp500_data(
    start_date: str = '2000-01-01',
    end_date: str = '2024-12-31'
) -> Tuple[Series, Series, DataFrame]:
    """
    Load and process S&P 500 historical data with returns calculation.

    This is the main entry point for loading market data. It fetches raw price data,
    calculates returns, and prepares the data for crisis period analysis.

    Args:
        start_date: Start date in 'YYYY-MM-DD' format.
        end_date: End date in 'YYYY-MM-DD' format.

    Returns:
        Tuple containing:
            - Series: Log returns.
            - Series: Simple percentage returns.
            - DataFrame: Full price data with OHLCV columns.

    Raises:
        DataValidationError: If input parameters are invalid.
        DataFetchError: If data fetching fails.
    """
    logger.info("=" * 80)
    logger.info("Starting S&P 500 data loading process")
    logger.info("=" * 80)
    
    try:
        # Fetch raw market data
        price_data = fetch_market_data(
            ticker='^GSPC',
            start_date=start_date,
            end_date=end_date
        )
        
        # Calculate returns
        log_returns, simple_returns = calculate_returns(price_data)
        
        logger.info("Data loading completed successfully")
        return log_returns, simple_returns, price_data
        
    except (DataValidationError, DataFetchError) as e:
        logger.error(f"Data loading failed: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error during data loading: {e}")
        raise DataFetchError(f"Unexpected error: {str(e)}") from e


def analyze_crisis_periods(
    returns: Series,
    crisis_periods: Optional[Dict[str, Dict[str, str]]] = None
) -> Dict[str, Dict[str, Any]]:
    """
    Analyze returns data across all defined crisis periods.

    Args:
        returns: Series of returns with DatetimeIndex.
        crisis_periods: Dictionary of crisis periods. If None, uses default CRISIS_PERIODS.

    Returns:
        Dictionary mapping crisis names to analysis results including:
            - data: Series of returns for the period
            - count: Number of observations
            - mean: Mean return
            - std: Standard deviation
            - min: Minimum return
            - max: Maximum return

    Raises:
        DataValidationError: If inputs are invalid.
    """
    if crisis_periods is None:
        crisis_periods = CRISIS_PERIODS
    
    results = {}
    
    for crisis_name in crisis_periods.keys():
        try:
            crisis_data = get_crisis_data(returns, crisis_name, crisis_periods)
            
            results[crisis_name] = {
                'data': crisis_data,
                'count': len(crisis_data),
                'mean': crisis_data.mean(),
                'std': crisis_data.std(),
                'min': crisis_data.min(),
                'max': crisis_data.max(),
                'start_date': crisis_periods[crisis_name]['start'],
                'end_date': crisis_periods[crisis_name]['end'],
                'description': crisis_periods[crisis_name].get('description', 'N/A')
            }
            
            logger.info(
                f"Crisis '{crisis_name}': {len(crisis_data)} observations, "
                f"mean return: {crisis_data.mean():.6f}, "
                f"volatility: {crisis_data.std():.6f}"
            )
            
        except CrisisDataError as e:
            logger.error(f"Failed to analyze {crisis_name}: {e}")
            results[crisis_name] = {
                'error': str(e),
                'count': 0
            }
    
    return results


def main() -> None:
    """
    Main execution function demonstrating the module's capabilities.
    
    This function serves as both a usage example and a validation script
    for the data loading and processing pipeline.
    """
    try:
        # Load S&P 500 data
        log_returns, simple_returns, _ = load_sp500_data(
            start_date='2000-01-01',
            end_date='2024-12-31'
        )
        
        # Display summary statistics
        print("\n" + "=" * 80)
        print("S&P 500 DATA SUMMARY")
        print("=" * 80)
        print(f"\nTotal observations: {len(log_returns)}")
        print(f"Date range: {log_returns.index.min()} to {log_returns.index.max()}")
        print(f"\nLog Returns Statistics:")
        print(f"  Mean:     {log_returns.mean():.6f}")
        print(f"  Std Dev:  {log_returns.std():.6f}")
        print(f"  Min:      {log_returns.min():.6f}")
        print(f"  Max:      {log_returns.max():.6f}")
        
        # Display first 5 rows
        print("\n" + "-" * 80)
        print("FIRST 5 ROWS OF RETURNS DATA")
        print("-" * 80)
        returns_df = pd.DataFrame({
            'Log_Returns': log_returns,
            'Simple_Returns': simple_returns
        })
        print(returns_df.head().to_string())
        
        # Analyze crisis periods
        print("\n" + "=" * 80)
        print("CRISIS PERIOD ANALYSIS")
        print("=" * 80)
        
        crisis_results = analyze_crisis_periods(log_returns)
        
        for crisis_name, stats in crisis_results.items():
            print(f"\n{crisis_name}:")
            print(f"  Description: {stats.get('description', 'N/A')}")
            print(f"  Period:      {stats.get('start_date', 'N/A')} to {stats.get('end_date', 'N/A')}")
            
            if 'error' in stats:
                print(f"  Status:      ERROR - {stats['error']}")
            else:
                print(f"  Data Points: {stats['count']}")
                print(f"  Mean Return: {stats['mean']:.6f}")
                print(f"  Volatility:  {stats['std']:.6f}")
                print(f"  Min Return:  {stats['min']:.6f}")
                print(f"  Max Return:  {stats['max']:.6f}")
        
        print("\n" + "=" * 80)
        print("DATA LOADING AND ANALYSIS COMPLETED SUCCESSFULLY")
        print("=" * 80 + "\n")
        
    except (DataValidationError, DataFetchError, CrisisDataError) as e:
        logger.error(f"Application error: {e}")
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
