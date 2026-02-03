"""
===================================================================================
VAR RESULTS VISUALIZATION ENGINE
===================================================================================

Purpose:
    Generate publication-quality visualizations for VaR model backtesting results.
    Creates three critical plots for quantitative finance reporting:
    1. Crisis Heatmap - Breach rates by model and period
    2. 2008 Deep Dive - Static vs. Dynamic volatility comparison
    3. Cumulative Breaches - Long-term model failure accumulation

Author: Rational Hedge
Date: 2026-02-03
Python: 3.9+
Dependencies: pandas, matplotlib, seaborn, data_loader

===================================================================================
"""

import logging
import sys
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
from matplotlib.dates import DateFormatter, MonthLocator

# Import crisis periods from data_loader
from data_loader import CRISIS_PERIODS

# ===================================================================================
# LOGGING CONFIGURATION
# ===================================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('visualize_results.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


# ===================================================================================
# CONFIGURATION
# ===================================================================================

class VisualizationConfig:
    """Configuration constants for all visualizations."""
    
    # File paths
    CSV_FILE = "var_results_full.csv"
    OUTPUT_HEATMAP = "var_heatmap.png"
    OUTPUT_2008_DIVE = "var_2008_deep_dive.png"
    OUTPUT_CUMULATIVE = "var_cumulative_breaches.png"
    
    # Plot style
    STYLE = 'seaborn-v0_8-darkgrid'
    
    # Figure sizes (width, height in inches)
    FIGSIZE_HEATMAP = (12, 6)
    FIGSIZE_2008 = (14, 7)
    FIGSIZE_CUMULATIVE = (14, 7)
    
    # DPI for high-quality output
    DPI = 300
    
    # Color schemes
    HEATMAP_CMAP = 'RdYlGn_r'  # Red=High Breach (Bad), Green=Low Breach (Good)
    HEATMAP_CENTER = 5.0  # Expected VaR breach rate
    
    # Model colors for line plots
    MODEL_COLORS = {
        'Historical_VaR': '#1f77b4',  # Blue
        'Parametric_VaR': '#d62728',  # Red
        'EWMA_VaR': '#2ca02c',        # Green
        'MC_VaR': '#ff7f0e',          # Orange
        'GARCH_VaR': '#9467bd'        # Purple
    }
    
    # Model display names (for legends)
    MODEL_NAMES = {
        'Historical_VaR': 'Historical',
        'Parametric_VaR': 'Parametric',
        'EWMA_VaR': 'EWMA',
        'MC_VaR': 'Monte Carlo',
        'GARCH_VaR': 'GARCH'
    }
    
    # Crisis display names
    CRISIS_NAMES = {
        '2008_Financial_Crisis': '2008 Financial Crisis',
        'COVID_Crash': 'COVID Crash (2020)',
        '2022_Crash': '2022 Bear Market',
        'SVB_Crisis': 'SVB Crisis (2023)'
    }
    
    # Expected breach rate (95% VaR = 5% expected breaches)
    EXPECTED_BREACH_RATE = 5.0


# ===================================================================================
# DATA LOADER
# ===================================================================================

class VaRDataLoader:
    """Load and validate VaR results from CSV."""
    
    def __init__(self, csv_file: str = VisualizationConfig.CSV_FILE):
        """
        Initialize data loader.
        
        Args:
            csv_file: Path to var_results_full.csv
        """
        self.csv_file = csv_file
        self.data = None
        self.model_columns = []
        
    def load_data(self) -> pd.DataFrame:
        """
        Load VaR results from CSV with proper datetime parsing.
        
        Returns:
            DataFrame with datetime index and VaR columns
            
        Raises:
            FileNotFoundError: If CSV file doesn't exist
            ValueError: If required columns are missing
        """
        logger.info("="*80)
        logger.info("LOADING VAR RESULTS DATA")
        logger.info("="*80)
        
        # Check file exists
        if not Path(self.csv_file).exists():
            error_msg = f"CSV file not found: {self.csv_file}"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)
        
        # Load CSV with datetime index
        logger.info(f"Reading CSV file: {self.csv_file}")
        self.data = pd.read_csv(
            self.csv_file,
            index_col=0,
            parse_dates=True
        )
        
        # Ensure index is proper DatetimeIndex (CSV may have timezone strings)
        self.data.index = pd.to_datetime(self.data.index, utc=True)
        logger.info(f"  Index converted to DatetimeIndex (timezone: {self.data.index.tz})")
        
        # Validate columns
        required_cols = ['Returns', 'Historical_VaR', 'Parametric_VaR', 
                        'EWMA_VaR', 'MC_VaR', 'GARCH_VaR']
        missing_cols = [col for col in required_cols if col not in self.data.columns]
        
        if missing_cols:
            error_msg = f"Missing required columns: {missing_cols}"
            logger.error(error_msg)
            raise ValueError(error_msg)
        
        # Extract model columns
        self.model_columns = [col for col in self.data.columns if col.endswith('_VaR')]
        
        logger.info(f"✓ Loaded {len(self.data)} observations")
        logger.info(f"  Date range: {self.data.index.min()} to {self.data.index.max()}")
        logger.info(f"  Columns: {list(self.data.columns)}")
        logger.info(f"  VaR models: {self.model_columns}")
        
        return self.data
    
    def get_crisis_data(self, crisis_key: str) -> pd.DataFrame:
        """
        Extract data for a specific crisis period.
        
        Args:
            crisis_key: Key from CRISIS_PERIODS dictionary
            
        Returns:
            DataFrame filtered to crisis period
        """
        if crisis_key not in CRISIS_PERIODS:
            raise ValueError(f"Unknown crisis: {crisis_key}")
        
        crisis_info = CRISIS_PERIODS[crisis_key]
        start = crisis_info['start']
        end = crisis_info['end']
        
        # Convert to pandas Timestamps with timezone handling
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        
        # Localize if needed
        if hasattr(self.data.index, 'tz') and self.data.index.tz is not None:
            start_ts = start_ts.tz_localize(self.data.index.tz)
            end_ts = end_ts.tz_localize(self.data.index.tz)
        
        crisis_data = self.data.loc[start_ts:end_ts].copy()
        
        logger.info(f"Crisis '{crisis_key}': {len(crisis_data)} observations from {start} to {end}")
        
        return crisis_data


# ===================================================================================
# PLOT 1: BREACH RATE HEATMAP
# ===================================================================================

class BreachHeatmapPlotter:
    """Create heatmap of breach rates by crisis period and model."""
    
    def __init__(self, data: pd.DataFrame, model_columns: list):
        """
        Initialize heatmap plotter.
        
        Args:
            data: Full DataFrame with VaR results
            model_columns: List of VaR model column names
        """
        self.data = data
        self.model_columns = model_columns
        
    def calculate_breach_rates(self) -> pd.DataFrame:
        """
        Calculate breach rates for each model during each crisis period.
        
        Returns:
            DataFrame with crisis names as index, model names as columns,
            breach rates (%) as values
        """
        logger.info("="*80)
        logger.info("CALCULATING BREACH RATES FOR HEATMAP")
        logger.info("="*80)
        
        breach_data = []
        
        for crisis_key, crisis_info in CRISIS_PERIODS.items():
            # Get crisis data
            start = crisis_info['start']
            end = crisis_info['end']
            start_ts = pd.Timestamp(start)
            end_ts = pd.Timestamp(end)
            
            if hasattr(self.data.index, 'tz') and self.data.index.tz is not None:
                start_ts = start_ts.tz_localize(self.data.index.tz)
                end_ts = end_ts.tz_localize(self.data.index.tz)
            
            crisis_df = self.data.loc[start_ts:end_ts].copy()
            
            if len(crisis_df) == 0:
                logger.warning(f"No data for crisis: {crisis_key}")
                continue
            
            # Calculate breach rates for each model
            rates = {}
            for model_col in self.model_columns:
                # Remove NaN values
                valid_mask = crisis_df[model_col].notna() & crisis_df['Returns'].notna()
                valid_data = crisis_df[valid_mask]
                
                if len(valid_data) == 0:
                    rates[model_col] = np.nan
                    continue
                
                # Count breaches (Return < VaR, since VaR is negative)
                breaches = (valid_data['Returns'] < valid_data[model_col]).sum()
                breach_rate = (breaches / len(valid_data)) * 100
                rates[model_col] = breach_rate
                
                logger.info(f"  {crisis_key} | {model_col:20s}: {breach_rate:6.2f}% ({breaches}/{len(valid_data)})")
            
            # Add to results
            crisis_name = VisualizationConfig.CRISIS_NAMES[crisis_key]
            breach_data.append({
                'Crisis': crisis_name,
                **rates
            })
        
        # Create DataFrame
        breach_df = pd.DataFrame(breach_data)
        breach_df.set_index('Crisis', inplace=True)
        
        # Rename columns to display names
        breach_df.columns = [VisualizationConfig.MODEL_NAMES[col] for col in breach_df.columns]
        
        logger.info(f"✓ Breach rates calculated for {len(breach_df)} crisis periods")
        
        return breach_df
    
    def plot_heatmap(self, breach_df: pd.DataFrame, output_file: str = VisualizationConfig.OUTPUT_HEATMAP):
        """
        Create and save heatmap visualization.
        
        Args:
            breach_df: DataFrame with breach rates
            output_file: Output filename
        """
        logger.info("="*80)
        logger.info("GENERATING BREACH RATE HEATMAP")
        logger.info("="*80)
        
        plt.style.use(VisualizationConfig.STYLE)
        
        fig, ax = plt.subplots(figsize=VisualizationConfig.FIGSIZE_HEATMAP)
        
        # Create heatmap with centered colormap
        sns.heatmap(
            breach_df,
            annot=True,
            fmt='.2f',
            cmap=VisualizationConfig.HEATMAP_CMAP,
            center=VisualizationConfig.HEATMAP_CENTER,
            cbar_kws={'label': 'Breach Rate (%)'},
            linewidths=0.5,
            linecolor='gray',
            ax=ax,
            vmin=0,
            vmax=30
        )
        
        # Add percentage symbols to annotations
        for text in ax.texts:
            text.set_text(text.get_text() + '%')
        
        # Formatting
        ax.set_title(
            'VaR Model Performance: Breach Rates During Crisis Periods\n'
            f'Expected Rate: {VisualizationConfig.EXPECTED_BREACH_RATE}% (95% Confidence)',
            fontsize=14,
            fontweight='bold',
            pad=20
        )
        ax.set_xlabel('VaR Model', fontsize=12, fontweight='bold')
        ax.set_ylabel('Crisis Period', fontsize=12, fontweight='bold')
        
        # Rotate y-axis labels for readability
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=VisualizationConfig.DPI, bbox_inches='tight')
        plt.close()
        
        logger.info(f"✓ Heatmap saved: {output_file}")
        logger.info(f"  Resolution: {VisualizationConfig.FIGSIZE_HEATMAP[0]}x{VisualizationConfig.FIGSIZE_HEATMAP[1]} @ {VisualizationConfig.DPI} DPI")


# ===================================================================================
# PLOT 2: 2008 DEEP DIVE (PARAMETRIC VS GARCH)
# ===================================================================================

class CrisisDeepDivePlotter:
    """Create detailed comparison plot for 2008 Financial Crisis."""
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize deep dive plotter.
        
        Args:
            data: Full DataFrame with VaR results
        """
        self.data = data
    
    def plot_2008_comparison(self, output_file: str = VisualizationConfig.OUTPUT_2008_DIVE):
        """
        Create 2008 deep dive: Parametric vs GARCH with context.
        
        Args:
            output_file: Output filename
        """
        logger.info("="*80)
        logger.info("GENERATING 2008 CRISIS DEEP DIVE")
        logger.info("="*80)
        
        # Get crisis period with 1 month buffer before/after
        crisis_info = CRISIS_PERIODS['2008_Financial_Crisis']
        crisis_start = crisis_info['start']
        crisis_end = crisis_info['end']
        
        # Add buffer
        buffer_start = pd.Timestamp(crisis_start) - pd.DateOffset(months=1)
        buffer_end = pd.Timestamp(crisis_end) + pd.DateOffset(months=1)
        
        # Handle timezone
        if hasattr(self.data.index, 'tz') and self.data.index.tz is not None:
            buffer_start = buffer_start.tz_localize(self.data.index.tz)
            buffer_end = buffer_end.tz_localize(self.data.index.tz)
            crisis_start_ts = pd.Timestamp(crisis_start).tz_localize(self.data.index.tz)
            crisis_end_ts = pd.Timestamp(crisis_end).tz_localize(self.data.index.tz)
        else:
            crisis_start_ts = pd.Timestamp(crisis_start)
            crisis_end_ts = pd.Timestamp(crisis_end)
        
        # Slice data
        plot_data = self.data.loc[buffer_start:buffer_end].copy()
        
        logger.info(f"  Plotting period: {buffer_start.date()} to {buffer_end.date()}")
        logger.info(f"  Crisis period: {crisis_start} to {crisis_end}")
        logger.info(f"  Total observations: {len(plot_data)}")
        
        # Create plot
        plt.style.use(VisualizationConfig.STYLE)
        
        fig, ax = plt.subplots(figsize=VisualizationConfig.FIGSIZE_2008)
        
        # Plot returns as semi-transparent area
        ax.fill_between(
            plot_data.index,
            0,
            plot_data['Returns'] * 100,  # Convert to percentage
            alpha=0.3,
            color='gray',
            label='Daily Returns'
        )
        
        # Plot Parametric VaR (Red, dashed)
        ax.plot(
            plot_data.index,
            plot_data['Parametric_VaR'] * 100,
            color='red',
            linestyle='--',
            linewidth=2,
            label='Parametric VaR (Static)',
            alpha=0.8
        )
        
        # Plot GARCH VaR (Orange, solid)
        ax.plot(
            plot_data.index,
            plot_data['GARCH_VaR'] * 100,
            color='orange',
            linestyle='-',
            linewidth=2.5,
            label='GARCH VaR (Dynamic)',
            alpha=0.9
        )
        
        # Highlight crisis period
        ax.axvspan(
            crisis_start_ts,
            crisis_end_ts,
            alpha=0.1,
            color='red',
            label='Crisis Period'
        )
        
        # Add horizontal line at 0
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
        
        # Formatting
        ax.set_title(
            '2008 Financial Crisis: Static vs. Dynamic Volatility Models\n'
            'Parametric VaR (Normal Distribution) vs. GARCH VaR (Time-Varying Volatility)',
            fontsize=14,
            fontweight='bold',
            pad=20
        )
        ax.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax.set_ylabel('Returns / VaR (%)', fontsize=12, fontweight='bold')
        
        # Format x-axis
        ax.xaxis.set_major_locator(MonthLocator())
        ax.xaxis.set_major_formatter(DateFormatter('%b %Y'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Add grid
        ax.grid(True, alpha=0.3)
        
        # Legend
        ax.legend(loc='lower left', fontsize=10, framealpha=0.9)
        
        # Add annotation
        ax.text(
            0.02, 0.98,
            'Note: GARCH adapts to increasing volatility faster than Parametric',
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3)
        )
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=VisualizationConfig.DPI, bbox_inches='tight')
        plt.close()
        
        logger.info(f"✓ 2008 deep dive saved: {output_file}")


# ===================================================================================
# PLOT 3: CUMULATIVE BREACHES
# ===================================================================================

class CumulativeBreachPlotter:
    """Create cumulative breach accumulation plot over entire dataset."""
    
    def __init__(self, data: pd.DataFrame, model_columns: list):
        """
        Initialize cumulative breach plotter.
        
        Args:
            data: Full DataFrame with VaR results
            model_columns: List of VaR model column names
        """
        self.data = data
        self.model_columns = model_columns
    
    def calculate_cumulative_breaches(self) -> pd.DataFrame:
        """
        Calculate cumulative breach counts for all models.
        
        Returns:
            DataFrame with cumulative breach counts
        """
        logger.info("="*80)
        logger.info("CALCULATING CUMULATIVE BREACHES")
        logger.info("="*80)
        
        cumulative_df = pd.DataFrame(index=self.data.index)
        
        for model_col in self.model_columns:
            # Create breach signal (1 if breach, 0 otherwise)
            breach_signal = (
                (self.data['Returns'] < self.data[model_col]) & 
                self.data[model_col].notna() & 
                self.data['Returns'].notna()
            ).astype(int)
            
            # Calculate cumulative sum
            cumulative_df[model_col] = breach_signal.cumsum()
            
            total_breaches = cumulative_df[model_col].iloc[-1]
            logger.info(f"  {model_col:20s}: {total_breaches} total breaches")
        
        return cumulative_df
    
    def plot_cumulative_breaches(self, cumulative_df: pd.DataFrame, 
                                 output_file: str = VisualizationConfig.OUTPUT_CUMULATIVE):
        """
        Create and save cumulative breach plot.
        
        Args:
            cumulative_df: DataFrame with cumulative breach counts
            output_file: Output filename
        """
        logger.info("="*80)
        logger.info("GENERATING CUMULATIVE BREACH PLOT")
        logger.info("="*80)
        
        plt.style.use(VisualizationConfig.STYLE)
        
        fig, ax = plt.subplots(figsize=VisualizationConfig.FIGSIZE_CUMULATIVE)
        
        # Plot cumulative breaches for each model
        for model_col in self.model_columns:
            display_name = VisualizationConfig.MODEL_NAMES[model_col]
            color = VisualizationConfig.MODEL_COLORS[model_col]
            
            ax.plot(
                cumulative_df.index,
                cumulative_df[model_col],
                label=display_name,
                color=color,
                linewidth=2,
                alpha=0.8
            )
        
        # Calculate expected breach line (5% of observations)
        total_obs = len(cumulative_df)
        expected_breaches = np.arange(total_obs) * (VisualizationConfig.EXPECTED_BREACH_RATE / 100)
        
        ax.plot(
            cumulative_df.index,
            expected_breaches,
            label='Expected (5%)',
            color='black',
            linestyle=':',
            linewidth=2,
            alpha=0.7
        )
        
        # Shade crisis periods
        for crisis_key, crisis_info in CRISIS_PERIODS.items():
            start_ts = pd.Timestamp(crisis_info['start'])
            end_ts = pd.Timestamp(crisis_info['end'])
            
            if hasattr(cumulative_df.index, 'tz') and cumulative_df.index.tz is not None:
                start_ts = start_ts.tz_localize(cumulative_df.index.tz)
                end_ts = end_ts.tz_localize(cumulative_df.index.tz)
            
            ax.axvspan(
                start_ts,
                end_ts,
                alpha=0.05,
                color='red'
            )
        
        # Formatting
        ax.set_title(
            'Cumulative VaR Breaches Over Time (2000-2024)\n'
            'How Models Accumulate Failures vs. Expected Rate',
            fontsize=14,
            fontweight='bold',
            pad=20
        )
        ax.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax.set_ylabel('Cumulative Breach Count', fontsize=12, fontweight='bold')
        
        # Format x-axis
        ax.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator(2))
        ax.xaxis.set_major_formatter(DateFormatter('%Y'))
        
        # Add grid
        ax.grid(True, alpha=0.3)
        
        # Legend
        ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
        
        # Add annotation
        final_breaches = {
            VisualizationConfig.MODEL_NAMES[col]: cumulative_df[col].iloc[-1] 
            for col in self.model_columns
        }
        annotation_text = 'Final Breach Counts:\n' + '\n'.join(
            [f'{name}: {count:.0f}' for name, count in sorted(final_breaches.items())]
        )
        
        ax.text(
            0.98, 0.02,
            annotation_text,
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment='bottom',
            horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3)
        )
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=VisualizationConfig.DPI, bbox_inches='tight')
        plt.close()
        
        logger.info(f"✓ Cumulative breach plot saved: {output_file}")


# ===================================================================================
# MAIN ORCHESTRATION
# ===================================================================================

def main():
    """Main execution function."""
    
    print("="*90)
    print(" "*30 + "VAR VISUALIZATION ENGINE")
    print("="*90)
    print()
    
    try:
        # Step 1: Load data
        print("[Step 1/4] Loading VaR results from CSV...")
        loader = VaRDataLoader()
        data = loader.load_data()
        print(f"✓ Loaded {len(data)} observations with {len(loader.model_columns)} models\n")
        
        # Step 2: Create heatmap
        print("[Step 2/4] Generating breach rate heatmap...")
        heatmap_plotter = BreachHeatmapPlotter(data, loader.model_columns)
        breach_df = heatmap_plotter.calculate_breach_rates()
        heatmap_plotter.plot_heatmap(breach_df)
        print(f"✓ Heatmap saved: {VisualizationConfig.OUTPUT_HEATMAP}\n")
        
        # Step 3: Create 2008 deep dive
        print("[Step 3/4] Generating 2008 crisis deep dive...")
        dive_plotter = CrisisDeepDivePlotter(data)
        dive_plotter.plot_2008_comparison()
        print(f"✓ 2008 deep dive saved: {VisualizationConfig.OUTPUT_2008_DIVE}\n")
        
        # Step 4: Create cumulative breach plot
        print("[Step 4/4] Generating cumulative breach plot...")
        cumulative_plotter = CumulativeBreachPlotter(data, loader.model_columns)
        cumulative_df = cumulative_plotter.calculate_cumulative_breaches()
        cumulative_plotter.plot_cumulative_breaches(cumulative_df)
        print(f"✓ Cumulative plot saved: {VisualizationConfig.OUTPUT_CUMULATIVE}\n")
        
        # Summary
        print("="*90)
        print(" "*30 + "VISUALIZATION COMPLETE")
        print("="*90)
        print()
        print("Generated files:")
        print(f"  1. {VisualizationConfig.OUTPUT_HEATMAP} - Crisis heatmap")
        print(f"  2. {VisualizationConfig.OUTPUT_2008_DIVE} - 2008 deep dive")
        print(f"  3. {VisualizationConfig.OUTPUT_CUMULATIVE} - Cumulative breaches")
        print()
        print("Next steps:")
        print("  • Review heatmap to identify best-performing models during crises")
        print("  • Analyze 2008 deep dive to see dynamic vs static volatility")
        print("  • Examine cumulative plot to assess long-term model stability")
        print()
        
    except Exception as e:
        logger.error(f"FATAL ERROR: {str(e)}", exc_info=True)
        print(f"\n❌ ERROR: {str(e)}")
        print("Check visualize_results.log for details")
        sys.exit(1)


if __name__ == "__main__":
    main()
