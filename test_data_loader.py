"""
Comprehensive unit tests for the data_loader module.

This test suite validates all functionality including data fetching, returns calculation,
crisis period extraction, error handling, and edge cases.

Author: Principal Software Engineering Team
Version: 1.0.0
"""

import sys
from datetime import datetime
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from data_loader import (
    CRISIS_PERIODS,
    CrisisDataError,
    DataFetchError,
    DataValidationError,
    analyze_crisis_periods,
    calculate_returns,
    fetch_market_data,
    get_crisis_data,
    load_sp500_data,
    validate_date_format,
    validate_date_range,
)


class TestDateValidation:
    """Test suite for date validation functions."""
    
    def test_validate_date_format_valid(self):
        """Test that valid date formats are accepted."""
        result = validate_date_format('2020-01-01')
        assert isinstance(result, datetime)
        assert result.year == 2020
        assert result.month == 1
        assert result.day == 1
    
    def test_validate_date_format_invalid(self):
        """Test that invalid date formats raise DataValidationError."""
        with pytest.raises(DataValidationError):
            validate_date_format('01-01-2020')
        
        with pytest.raises(DataValidationError):
            validate_date_format('2020/01/01')
        
        with pytest.raises(DataValidationError):
            validate_date_format('not-a-date')
    
    def test_validate_date_range_valid(self):
        """Test that valid date ranges are accepted."""
        # Should not raise any exception
        validate_date_range('2020-01-01', '2020-12-31')
    
    def test_validate_date_range_invalid(self):
        """Test that invalid date ranges raise DataValidationError."""
        with pytest.raises(DataValidationError):
            validate_date_range('2020-12-31', '2020-01-01')
        
        with pytest.raises(DataValidationError):
            validate_date_range('2020-01-01', '2020-01-01')


class TestCalculateReturns:
    """Test suite for returns calculation functionality."""
    
    def test_calculate_returns_valid_data(self):
        """Test returns calculation with valid price data."""
        # Create sample price data
        dates = pd.date_range('2020-01-01', periods=5, freq='D')
        prices = [100.0, 105.0, 103.0, 108.0, 110.0]
        price_data = pd.DataFrame({'Close': prices}, index=dates)
        
        log_returns, simple_returns = calculate_returns(price_data)
        
        # Validate output types
        assert isinstance(log_returns, pd.Series)
        assert isinstance(simple_returns, pd.Series)
        
        # Validate length (should be n-1 after dropping first NaN)
        assert len(log_returns) == 4
        assert len(simple_returns) == 4
        
        # Validate no NaN values
        assert not log_returns.isnull().any()
        assert not simple_returns.isnull().any()
        
        # Validate first log return calculation
        expected_log_return = np.log(105.0 / 100.0)
        assert np.isclose(log_returns.iloc[0], expected_log_return)
        
        # Validate first simple return calculation
        expected_simple_return = (105.0 - 100.0) / 100.0
        assert np.isclose(simple_returns.iloc[0], expected_simple_return)
    
    def test_calculate_returns_empty_dataframe(self):
        """Test that empty DataFrame raises DataValidationError."""
        empty_df = pd.DataFrame()
        
        with pytest.raises(DataValidationError):
            calculate_returns(empty_df)
    
    def test_calculate_returns_missing_close_column(self):
        """Test that missing 'Close' column raises DataValidationError."""
        dates = pd.date_range('2020-01-01', periods=5, freq='D')
        price_data = pd.DataFrame({'Price': [100, 101, 102, 103, 104]}, index=dates)
        
        with pytest.raises(DataValidationError, match="must contain 'Close' column"):
            calculate_returns(price_data)
    
    def test_calculate_returns_non_positive_prices(self):
        """Test handling of non-positive prices."""
        dates = pd.date_range('2020-01-01', periods=5, freq='D')
        prices = [100.0, 0.0, -10.0, 105.0, 110.0]  # Invalid prices
        price_data = pd.DataFrame({'Close': prices}, index=dates)
        
        # Should raise error due to infinite log returns
        with pytest.raises(DataValidationError, match="infinite"):
            calculate_returns(price_data)
    
    def test_calculate_returns_all_null_prices(self):
        """Test that all-null prices raise DataValidationError."""
        dates = pd.date_range('2020-01-01', periods=5, freq='D')
        prices = [np.nan] * 5
        price_data = pd.DataFrame({'Close': prices}, index=dates)
        
        with pytest.raises(DataValidationError, match="All 'Close' prices are null"):
            calculate_returns(price_data)


class TestGetCrisisData:
    """Test suite for crisis data extraction functionality."""
    
    def create_sample_returns(self) -> pd.Series:
        """Helper method to create sample returns data."""
        dates = pd.date_range('2008-01-01', '2024-12-31', freq='D')
        returns = pd.Series(np.random.randn(len(dates)) * 0.01, index=dates)
        return returns
    
    def test_get_crisis_data_valid(self):
        """Test extraction of valid crisis period data."""
        returns = self.create_sample_returns()
        
        crisis_data = get_crisis_data(returns, '2008_Financial_Crisis')
        
        assert isinstance(crisis_data, pd.Series)
        assert len(crisis_data) > 0
        
        # Validate date range
        assert crisis_data.index.min() >= pd.Timestamp('2008-09-01')
        assert crisis_data.index.max() <= pd.Timestamp('2008-12-31')
    
    def test_get_crisis_data_all_crises(self):
        """Test that all defined crisis periods can be extracted."""
        returns = self.create_sample_returns()
        
        for crisis_name in CRISIS_PERIODS.keys():
            crisis_data = get_crisis_data(returns, crisis_name)
            assert len(crisis_data) > 0, f"No data found for {crisis_name}"
    
    def test_get_crisis_data_invalid_crisis_name(self):
        """Test that invalid crisis name raises CrisisDataError."""
        returns = self.create_sample_returns()
        
        with pytest.raises(CrisisDataError, match="not found"):
            get_crisis_data(returns, 'NonexistentCrisis')
    
    def test_get_crisis_data_empty_series(self):
        """Test that empty returns series raises DataValidationError."""
        empty_returns = pd.Series(dtype=float)
        
        with pytest.raises(DataValidationError, match="empty"):
            get_crisis_data(empty_returns, '2008_Financial_Crisis')
    
    def test_get_crisis_data_non_datetime_index(self):
        """Test that non-DatetimeIndex raises DataValidationError."""
        returns = pd.Series([0.01, 0.02, 0.03], index=[0, 1, 2])
        
        with pytest.raises(DataValidationError, match="DatetimeIndex"):
            get_crisis_data(returns, '2008_Financial_Crisis')
    
    def test_get_crisis_data_no_data_in_period(self):
        """Test handling when no data exists for crisis period."""
        # Create returns data that doesn't overlap with crisis period
        dates = pd.date_range('2000-01-01', '2007-12-31', freq='D')
        returns = pd.Series(np.random.randn(len(dates)) * 0.01, index=dates)
        
        with pytest.raises(CrisisDataError, match="No data available"):
            get_crisis_data(returns, '2008_Financial_Crisis')
    
    def test_get_crisis_data_custom_crisis_periods(self):
        """Test using custom crisis periods dictionary."""
        returns = self.create_sample_returns()
        
        custom_periods = {
            'Custom_Crisis': {
                'start': '2010-01-01',
                'end': '2010-12-31',
                'description': 'Test crisis'
            }
        }
        
        crisis_data = get_crisis_data(returns, 'Custom_Crisis', custom_periods)
        
        assert len(crisis_data) > 0
        assert crisis_data.index.min() >= pd.Timestamp('2010-01-01')
        assert crisis_data.index.max() <= pd.Timestamp('2010-12-31')


class TestFetchMarketData:
    """Test suite for market data fetching functionality."""
    
    @patch('data_loader.yf.Ticker')
    def test_fetch_market_data_success(self, mock_ticker):
        """Test successful data fetching."""
        # Mock the yfinance Ticker and history response
        mock_history = pd.DataFrame({
            'Close': [100, 101, 102, 103, 104],
            'Open': [99, 100, 101, 102, 103],
            'High': [101, 102, 103, 104, 105],
            'Low': [98, 99, 100, 101, 102],
            'Volume': [1000000] * 5
        }, index=pd.date_range('2020-01-01', periods=5, freq='D'))
        
        mock_ticker_instance = Mock()
        mock_ticker_instance.history.return_value = mock_history
        mock_ticker.return_value = mock_ticker_instance
        
        result = fetch_market_data('^GSPC', '2020-01-01', '2020-01-05')
        
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 5
        assert 'Close' in result.columns
    
    def test_fetch_market_data_invalid_ticker(self):
        """Test that invalid ticker raises DataValidationError."""
        with pytest.raises(DataValidationError, match="non-empty string"):
            fetch_market_data('', '2020-01-01', '2020-12-31')
        
        with pytest.raises(DataValidationError):
            fetch_market_data('   ', '2020-01-01', '2020-12-31')
    
    def test_fetch_market_data_invalid_date_range(self):
        """Test that invalid date range raises DataValidationError."""
        with pytest.raises(DataValidationError):
            fetch_market_data('^GSPC', '2020-12-31', '2020-01-01')
    
    @patch('data_loader.yf.Ticker')
    def test_fetch_market_data_empty_response(self, mock_ticker):
        """Test handling of empty data response."""
        mock_ticker_instance = Mock()
        mock_ticker_instance.history.return_value = pd.DataFrame()
        mock_ticker.return_value = mock_ticker_instance
        
        with pytest.raises(DataFetchError, match="No data returned"):
            fetch_market_data('^GSPC', '2020-01-01', '2020-12-31')


class TestAnalyzeCrisisPeriods:
    """Test suite for crisis period analysis functionality."""
    
    def create_sample_returns(self) -> pd.Series:
        """Helper method to create sample returns data."""
        dates = pd.date_range('2008-01-01', '2024-12-31', freq='D')
        returns = pd.Series(np.random.randn(len(dates)) * 0.01, index=dates)
        return returns
    
    def test_analyze_crisis_periods_all_crises(self):
        """Test analysis of all crisis periods."""
        returns = self.create_sample_returns()
        
        results = analyze_crisis_periods(returns)
        
        assert isinstance(results, dict)
        assert len(results) == len(CRISIS_PERIODS)
        
        # Validate structure of results
        for crisis_name, stats in results.items():
            if 'error' not in stats:
                assert 'data' in stats
                assert 'count' in stats
                assert 'mean' in stats
                assert 'std' in stats
                assert 'min' in stats
                assert 'max' in stats
                assert stats['count'] > 0
    
    def test_analyze_crisis_periods_statistics(self):
        """Test that statistical measures are computed correctly."""
        returns = self.create_sample_returns()
        
        results = analyze_crisis_periods(returns)
        
        for crisis_name, stats in results.items():
            if 'error' not in stats:
                crisis_data = stats['data']
                
                # Validate statistics match manual calculation
                assert np.isclose(stats['mean'], crisis_data.mean())
                assert np.isclose(stats['std'], crisis_data.std())
                assert np.isclose(stats['min'], crisis_data.min())
                assert np.isclose(stats['max'], crisis_data.max())
                assert stats['count'] == len(crisis_data)


class TestCrisisPeriods:
    """Test suite for validating crisis period definitions."""
    
    def test_crisis_periods_structure(self):
        """Test that CRISIS_PERIODS has correct structure."""
        assert isinstance(CRISIS_PERIODS, dict)
        assert len(CRISIS_PERIODS) == 4
        
        required_crises = [
            '2008_Financial_Crisis',
            'COVID_Crash',
            '2022_Crash',
            'SVB_Crisis'
        ]
        
        for crisis_name in required_crises:
            assert crisis_name in CRISIS_PERIODS
    
    def test_crisis_periods_date_validity(self):
        """Test that all crisis periods have valid date ranges."""
        for crisis_name, crisis_info in CRISIS_PERIODS.items():
            assert 'start' in crisis_info
            assert 'end' in crisis_info
            
            # Validate date formats
            start_date = validate_date_format(crisis_info['start'])
            end_date = validate_date_format(crisis_info['end'])
            
            # Validate start is before end
            assert start_date < end_date, f"Invalid date range for {crisis_name}"
    
    def test_crisis_periods_specific_dates(self):
        """Test that crisis periods match expected dates."""
        assert CRISIS_PERIODS['2008_Financial_Crisis']['start'] == '2008-09-01'
        assert CRISIS_PERIODS['2008_Financial_Crisis']['end'] == '2008-12-31'
        
        assert CRISIS_PERIODS['COVID_Crash']['start'] == '2020-02-01'
        assert CRISIS_PERIODS['COVID_Crash']['end'] == '2020-04-30'
        
        assert CRISIS_PERIODS['2022_Crash']['start'] == '2022-01-01'
        assert CRISIS_PERIODS['2022_Crash']['end'] == '2022-10-31'
        
        assert CRISIS_PERIODS['SVB_Crisis']['start'] == '2023-03-01'
        assert CRISIS_PERIODS['SVB_Crisis']['end'] == '2023-03-31'


# Integration tests (these require network access and may be slow)
class TestIntegration:
    """Integration tests for end-to-end functionality."""
    
    @pytest.mark.slow
    @pytest.mark.integration
    def test_load_sp500_data_integration(self):
        """
        Integration test for loading real S&P 500 data.
        
        Note: This test requires network access and may be slow.
        Mark with @pytest.mark.slow to skip in fast test runs.
        """
        log_returns, simple_returns, price_data = load_sp500_data(
            start_date='2023-01-01',
            end_date='2023-12-31'
        )
        
        # Validate outputs
        assert isinstance(log_returns, pd.Series)
        assert isinstance(simple_returns, pd.Series)
        assert isinstance(price_data, pd.DataFrame)
        
        # Validate data quality
        assert len(log_returns) > 200  # Expect ~252 trading days per year
        assert not log_returns.isnull().any()
        assert not np.isinf(log_returns).any()


if __name__ == '__main__':
    # Run tests with coverage report
    pytest.main([
        __file__,
        '-v',
        '--cov=data_loader',
        '--cov-report=term-missing',
        '--cov-report=html'
    ])
