"""
Data Transformation Script for 0DTE QQQ Options.

Transforms 1-second OHLC data into 1-minute OHLCV bars with:
- Market hours filtering (09:30-16:00 EST)
- Gap handling with forward-fill
- Feature engineering (Log Returns, RSI)
- Target variable creation (+3% before -3% within 300 minutes)
- Class balancing via random undersampling

Author: Data Engineer
"""

import os
import glob
from typing import Dict, Any, Optional, Tuple, List
from datetime import time

import numpy as np
import pandas as pd
from tqdm import tqdm

# Try to import TA-Lib, fall back to manual calculation if not available
try:
    import talib
    TALIB_AVAILABLE = True
except ImportError:
    TALIB_AVAILABLE = False
    print("Warning: TA-Lib not available. Using manual RSI calculation.")


# =============================================================================
# CONSTANTS
# =============================================================================

MARKET_OPEN = time(9, 30)
MARKET_CLOSE = time(16, 0)
RESAMPLE_FREQ = '1min'
RSI_PERIOD = 14
TP_PCT = 0.03  # +3% take profit
SL_PCT = 0.03  # -3% stop loss
LOOKAHEAD_MINUTES = 300
CLASS_BALANCE_THRESHOLD = 0.60  # 60/40 imbalance threshold
TARGET_BALANCE = 0.50  # 50/50 target distribution


# =============================================================================
# RESAMPLING FUNCTIONS
# =============================================================================

def resample_to_1min(
    df: pd.DataFrame,
    price_col: str = 'close',
    high_col: str = 'high',
    low_col: str = 'low',
    open_col: str = 'open',
    volume_col: str = 'volume'
) -> pd.DataFrame:
    """
    Resample 1-second OHLC data to 1-minute OHLCV bars.
    
    Logic Proof:
    ------------
    Standard OHLCV resampling rules:
    - Open: First value in the period
    - High: Maximum value in the period
    - Low: Minimum value in the period
    - Close: Last value in the period
    - Volume: Sum of all values in the period
    
    Args:
        df: DataFrame with 1-second OHLC data (must have datetime index or 'time' column)
        price_col: Column name for close price
        high_col: Column name for high price
        low_col: Column name for low price
        open_col: Column name for open price
        volume_col: Column name for volume
        
    Returns:
        DataFrame with 1-minute OHLCV bars
    """
    # Ensure datetime index
    if 'time' in df.columns:
        df = df.set_index('time')
    
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    
    # Define aggregation rules
    agg_dict = {}
    
    if open_col in df.columns:
        agg_dict[open_col] = 'first'
    if high_col in df.columns:
        agg_dict[high_col] = 'max'
    if low_col in df.columns:
        agg_dict[low_col] = 'min'
    if price_col in df.columns:
        agg_dict[price_col] = 'last'
    if volume_col in df.columns:
        agg_dict[volume_col] = 'sum'
    
    # Include any other numeric columns
    for col in df.columns:
        if col not in agg_dict and pd.api.types.is_numeric_dtype(df[col]):
            agg_dict[col] = 'last'
    
    # Resample
    df_resampled = df.resample(RESAMPLE_FREQ).agg(agg_dict)
    
    return df_resampled


def filter_market_hours(
    df: pd.DataFrame,
    market_open: time = MARKET_OPEN,
    market_close: time = MARKET_CLOSE
) -> pd.DataFrame:
    """
    Filter DataFrame to only include market hours (09:30-16:00 EST).
    
    Args:
        df: DataFrame with datetime index
        market_open: Market open time (default: 09:30)
        market_close: Market close time (default: 16:00)
        
    Returns:
        DataFrame filtered to market hours only
    """
    # Get time component of index
    times = df.index.time
    
    # Create mask for market hours
    mask = (times >= market_open) & (times < market_close)
    
    return df[mask]


def handle_gaps(
    df: pd.DataFrame,
    ohlc_cols: List[str],
    volume_col: str = 'volume'
) -> pd.DataFrame:
    """
    Handle gaps in 1-minute data using forward-fill for OHLC, 0 for Volume.
    
    Logic Proof:
    ------------
    When a minute has no trades:
    - OHLC should carry forward the last known values (market hasn't moved)
    - Volume should be 0 (no trades occurred)
    
    Args:
        df: DataFrame with 1-minute OHLCV data
        ohlc_cols: List of OHLC column names to forward-fill
        volume_col: Volume column name (will be filled with 0)
        
    Returns:
        DataFrame with gaps handled
    """
    df = df.copy()
    
    # Forward-fill OHLC columns
    for col in ohlc_cols:
        if col in df.columns:
            df[col] = df[col].ffill()
    
    # Fill volume with 0 for gaps
    if volume_col in df.columns:
        df[volume_col] = df[volume_col].fillna(0)
    
    return df


# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

def calculate_log_returns(
    df: pd.DataFrame,
    price_col: str = 'close'
) -> pd.Series:
    """
    Calculate log returns from price series.
    
    Logic Proof:
    ------------
    Log returns = ln(P_t / P_{t-1}) = ln(P_t) - ln(P_{t-1})
    
    Properties:
    - Additive over time (log(P_t/P_0) = sum of log returns)
    - Approximately equal to simple returns for small changes
    - More normally distributed than simple returns
    
    Args:
        df: DataFrame with price data
        price_col: Column name for price
        
    Returns:
        Series of log returns
    """
    prices = pd.to_numeric(df[price_col], errors='coerce')
    log_returns = np.log(prices / prices.shift(1))
    return log_returns


def calculate_rsi(
    df: pd.DataFrame,
    price_col: str = 'close',
    period: int = RSI_PERIOD
) -> pd.Series:
    """
    Calculate Relative Strength Index (RSI).
    
    Logic Proof:
    ------------
    RSI = 100 - (100 / (1 + RS))
    where RS = Average Gain / Average Loss over `period` bars
    
    Uses Wilder's smoothing method (exponential moving average).
    
    Args:
        df: DataFrame with price data
        price_col: Column name for price
        period: RSI period (default: 14)
        
    Returns:
        Series of RSI values
    """
    prices = pd.to_numeric(df[price_col], errors='coerce')
    
    if TALIB_AVAILABLE:
        rsi = talib.RSI(prices.values.astype(np.float64), timeperiod=period)
        return pd.Series(rsi, index=df.index, name='rsi')
    else:
        # Manual RSI calculation using Wilder's smoothing
        delta = prices.diff()
        
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)
        
        # Use exponential moving average with Wilder's smoothing
        # Wilder's smoothing: alpha = 1/period
        avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi


def add_technical_features(
    df: pd.DataFrame,
    price_col: str = 'close'
) -> pd.DataFrame:
    """
    Add technical features to DataFrame.
    
    Args:
        df: DataFrame with OHLCV data
        price_col: Column name for close price
        
    Returns:
        DataFrame with added features
    """
    df = df.copy()
    
    # Log Returns
    df['log_returns'] = calculate_log_returns(df, price_col)
    
    # RSI (14)
    df['rsi'] = calculate_rsi(df, price_col, RSI_PERIOD)
    
    return df


# =============================================================================
# TARGET VARIABLE CREATION
# =============================================================================

def create_target_variable(
    df: pd.DataFrame,
    price_col: str = 'close',
    high_col: str = 'high',
    low_col: str = 'low',
    tp_pct: float = TP_PCT,
    sl_pct: float = SL_PCT,
    lookahead: int = LOOKAHEAD_MINUTES
) -> np.ndarray:
    """
    Create binary target variable based on TP/SL within lookahead window.
    
    Logic Proof:
    ------------
    For each bar at time t:
    - Look forward up to `lookahead` minutes
    - Label = 1 if price hits +tp_pct% before hitting -sl_pct%
    - Label = 0 if price hits -sl_pct% first, or neither is hit
    
    This is a forward-looking label suitable for backtesting.
    
    Args:
        df: DataFrame with OHLCV data
        price_col: Column for entry price
        high_col: Column for high price (TP detection)
        low_col: Column for low price (SL detection)
        tp_pct: Take profit percentage (default: 0.03 = 3%)
        sl_pct: Stop loss percentage (default: 0.03 = 3%)
        lookahead: Maximum minutes to look ahead (default: 300)
        
    Returns:
        NumPy array of binary labels
    """
    prices = df[price_col].values
    highs = df[high_col].values
    lows = df[low_col].values
    n = len(prices)
    
    labels = np.zeros(n, dtype=np.int32)
    
    for i in tqdm(range(n), desc="Creating labels", leave=False):
        entry_price = prices[i]
        
        if entry_price <= 0 or np.isnan(entry_price):
            labels[i] = 0
            continue
        
        tp_target = entry_price * (1 + tp_pct)
        sl_target = entry_price * (1 - sl_pct)
        
        # Look forward up to lookahead minutes
        end_idx = min(i + lookahead + 1, n)
        
        for j in range(i + 1, end_idx):
            future_high = highs[j]
            future_low = lows[j]
            
            # Check if NaN
            if np.isnan(future_high) or np.isnan(future_low):
                continue
            
            tp_hit = future_high >= tp_target
            sl_hit = future_low <= sl_target
            
            if tp_hit and sl_hit:
                # Both hit in same bar - conservative: count as loss
                labels[i] = 0
                break
            elif tp_hit:
                labels[i] = 1
                break
            elif sl_hit:
                labels[i] = 0
                break
        # If loop completes without break, label stays 0
    
    return labels


# =============================================================================
# CLASS BALANCING
# =============================================================================

def check_class_balance(
    y: np.ndarray
) -> Dict[str, float]:
    """
    Check class distribution.
    
    Args:
        y: Binary labels array
        
    Returns:
        Dictionary with class counts and ratios
    """
    n_total = len(y)
    n_positive = int(np.sum(y == 1))
    n_negative = int(np.sum(y == 0))
    
    ratio_positive = n_positive / n_total if n_total > 0 else 0
    ratio_negative = n_negative / n_total if n_total > 0 else 0
    
    return {
        'n_total': n_total,
        'n_positive': n_positive,
        'n_negative': n_negative,
        'ratio_positive': ratio_positive,
        'ratio_negative': ratio_negative,
        'majority_class': 0 if n_negative > n_positive else 1,
        'is_imbalanced': max(ratio_positive, ratio_negative) > CLASS_BALANCE_THRESHOLD
    }


def random_undersample(
    X: np.ndarray,
    y: np.ndarray,
    target_ratio: float = TARGET_BALANCE,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Perform random undersampling on majority class.
    
    Logic Proof:
    ------------
    To achieve 50/50 balance:
    1. Identify majority class
    2. Randomly sample from majority to match minority count
    3. Combine with full minority class
    
    Args:
        X: Feature array of shape (n_samples, ...)
        y: Label array of shape (n_samples,)
        target_ratio: Target ratio for each class (default: 0.5)
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (X_balanced, y_balanced)
    """
    np.random.seed(seed)
    
    # Get indices for each class
    idx_positive = np.where(y == 1)[0]
    idx_negative = np.where(y == 0)[0]
    
    n_positive = len(idx_positive)
    n_negative = len(idx_negative)
    
    if n_positive == 0 or n_negative == 0:
        print("Warning: One class has 0 samples. Cannot balance.")
        return X, y
    
    # Determine which class is majority
    if n_negative > n_positive:
        # Undersample negatives
        n_target = n_positive
        idx_majority = idx_negative
        idx_minority = idx_positive
    else:
        # Undersample positives
        n_target = n_negative
        idx_majority = idx_positive
        idx_minority = idx_negative
    
    # Random sample from majority
    idx_majority_sampled = np.random.choice(
        idx_majority, size=n_target, replace=False
    )
    
    # Combine indices
    idx_balanced = np.concatenate([idx_minority, idx_majority_sampled])
    
    # Shuffle
    np.random.shuffle(idx_balanced)
    
    return X[idx_balanced], y[idx_balanced]


# =============================================================================
# MAIN TRANSFORMATION PIPELINE
# =============================================================================

def transform_options_data(
    input_path: str,
    output_path: Optional[str] = None,
    call_prefix: str = 'call_',
    put_prefix: str = 'put_',
    balance_classes: bool = True,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Full transformation pipeline for 1-second options data.
    
    Steps:
    1. Load raw 1-second data
    2. Resample to 1-minute OHLCV
    3. Filter to market hours
    4. Handle gaps with forward-fill
    5. Calculate technical features (Log Returns, RSI)
    6. Create target variable
    7. Balance classes if needed
    
    Args:
        input_path: Path to input CSV or directory of CSVs
        output_path: Optional path to save transformed data
        call_prefix: Prefix for call option columns
        put_prefix: Prefix for put option columns
        balance_classes: Whether to perform class balancing
        seed: Random seed
        
    Returns:
        Dictionary with transformed data and metadata
    """
    print("\n" + "="*70)
    print("DATA TRANSFORMATION PIPELINE")
    print("="*70)
    
    # Validate input path exists
    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"Input path does not exist: '{input_path}'\n"
            f"Please provide a valid path to CSV file(s).\n"
            f"  - For a single file: python data_transform.py /path/to/data.csv\n"
            f"  - For a directory: python data_transform.py /path/to/data_folder/"
        )
    
    # Load data
    print("\n1. Loading data...")
    if os.path.isdir(input_path):
        csv_files = glob.glob(os.path.join(input_path, "*.csv"))
        if not csv_files:
            raise ValueError(f"No CSV files found in {input_path}")
        
        dfs = []
        for f in tqdm(csv_files, desc="Loading files"):
            df = pd.read_csv(f, parse_dates=['time'])
            dfs.append(df)
        
        df_raw = pd.concat(dfs, ignore_index=True)
        df_raw = df_raw.sort_values('time').reset_index(drop=True)
    else:
        df_raw = pd.read_csv(input_path, parse_dates=['time'])
    
    print(f"  Loaded {len(df_raw)} rows")
    
    # Determine column structure
    # Try to find call option columns
    price_col = None
    high_col = None
    low_col = None
    open_col = None
    volume_col = None
    
    for col in df_raw.columns:
        if 'close' in col.lower():
            if 'call' in col.lower():
                price_col = col
        if 'high' in col.lower():
            if 'call' in col.lower():
                high_col = col
        if 'low' in col.lower():
            if 'call' in col.lower():
                low_col = col
        if 'open' in col.lower():
            if 'call' in col.lower():
                open_col = col
        if 'volume' in col.lower():
            if 'call' in col.lower():
                volume_col = col
    
    # Fallback to generic columns
    if price_col is None:
        price_col = 'close' if 'close' in df_raw.columns else df_raw.columns[1]
    if high_col is None:
        high_col = 'high' if 'high' in df_raw.columns else price_col
    if low_col is None:
        low_col = 'low' if 'low' in df_raw.columns else price_col
    if open_col is None:
        open_col = 'open' if 'open' in df_raw.columns else price_col
    if volume_col is None:
        volume_col = 'volume' if 'volume' in df_raw.columns else None
    
    print(f"  Using columns: open={open_col}, high={high_col}, low={low_col}, close={price_col}")
    
    # Resample to 1-minute
    print("\n2. Resampling to 1-minute bars...")
    
    # Ensure 'time' column is datetime
    if not pd.api.types.is_datetime64_any_dtype(df_raw['time']):
        df_raw['time'] = pd.to_datetime(df_raw['time'])
    
    # Set as DatetimeIndex
    df_raw = df_raw.set_index('time')
    
    # Verify index is DatetimeIndex
    if not isinstance(df_raw.index, pd.DatetimeIndex):
        df_raw.index = pd.DatetimeIndex(df_raw.index)
    
    # Build aggregation dict
    agg_dict = {
        open_col: 'first',
        high_col: 'max',
        low_col: 'min',
        price_col: 'last'
    }
    if volume_col and volume_col in df_raw.columns:
        agg_dict[volume_col] = 'sum'
    
    # Add other columns
    for col in df_raw.columns:
        if col not in agg_dict:
            if pd.api.types.is_numeric_dtype(df_raw[col]):
                agg_dict[col] = 'last'
    
    df_1min = df_raw.resample(RESAMPLE_FREQ).agg(agg_dict)
    
    # Ensure all numeric columns have proper dtype after resampling
    for col in df_1min.columns:
        if df_1min[col].dtype == 'object':
            df_1min[col] = pd.to_numeric(df_1min[col], errors='coerce')
    
    print(f"  Resampled to {len(df_1min)} 1-minute bars")
    
    # Filter market hours
    print("\n3. Filtering to market hours (09:30-16:00 EST)...")
    df_1min = filter_market_hours(df_1min)
    print(f"  After filtering: {len(df_1min)} bars")
    
    # Handle gaps
    print("\n4. Handling gaps (forward-fill OHLC, Volume=0)...")
    ohlc_cols = [c for c in [open_col, high_col, low_col, price_col] if c in df_1min.columns]
    
    # Create complete minute index for each trading day
    df_1min = df_1min.copy()
    
    # Forward-fill OHLC
    for col in ohlc_cols:
        df_1min[col] = df_1min[col].ffill()
    
    # Fill volume with 0
    if volume_col and volume_col in df_1min.columns:
        df_1min[volume_col] = df_1min[volume_col].fillna(0)
    
    # Drop rows where price is still NaN (beginning of data)
    df_1min = df_1min.dropna(subset=[price_col])
    print(f"  After gap handling: {len(df_1min)} bars")
    
    # Add technical features
    print("\n5. Calculating technical features...")
    df_1min['log_returns'] = calculate_log_returns(df_1min, price_col)
    df_1min['rsi'] = calculate_rsi(df_1min, price_col, RSI_PERIOD)
    print(f"  Added: log_returns, rsi")
    
    # Create target variable
    print("\n6. Creating target variable (+3% before -3%, 300min lookahead)...")
    labels = create_target_variable(
        df_1min,
        price_col=price_col,
        high_col=high_col,
        low_col=low_col,
        tp_pct=TP_PCT,
        sl_pct=SL_PCT,
        lookahead=LOOKAHEAD_MINUTES
    )
    df_1min['target'] = labels
    
    # Check class balance
    balance_info = check_class_balance(labels)
    print(f"  Class distribution:")
    print(f"    Positive (1): {balance_info['n_positive']} ({balance_info['ratio_positive']*100:.1f}%)")
    print(f"    Negative (0): {balance_info['n_negative']} ({balance_info['ratio_negative']*100:.1f}%)")
    print(f"    Imbalanced: {balance_info['is_imbalanced']}")
    
    # Balance classes if needed
    balanced_data = None
    if balance_classes and balance_info['is_imbalanced']:
        print("\n7. Performing random undersampling for class balance...")
        
        # Get feature columns (exclude target and non-numeric)
        feature_cols = [c for c in df_1min.columns 
                       if c != 'target' and pd.api.types.is_numeric_dtype(df_1min[c])]
        
        X = df_1min[feature_cols].values
        y = df_1min['target'].values
        
        # Remove NaN rows
        valid_mask = ~np.any(np.isnan(X), axis=1)
        X_valid = X[valid_mask]
        y_valid = y[valid_mask]
        
        X_balanced, y_balanced = random_undersample(X_valid, y_valid, seed=seed)
        
        new_balance = check_class_balance(y_balanced)
        print(f"  After balancing:")
        print(f"    Positive (1): {new_balance['n_positive']} ({new_balance['ratio_positive']*100:.1f}%)")
        print(f"    Negative (0): {new_balance['n_negative']} ({new_balance['ratio_negative']*100:.1f}%)")
        
        balanced_data = {
            'X': X_balanced,
            'y': y_balanced,
            'feature_cols': feature_cols
        }
    
    # Reset index for output
    df_1min = df_1min.reset_index()
    
    # Save if path provided
    if output_path:
        print(f"\n8. Saving to {output_path}...")
        df_1min.to_csv(output_path, index=False)
        print(f"  Saved {len(df_1min)} rows")
    
    # Summary
    print("\n" + "="*70)
    print("TRANSFORMATION COMPLETE")
    print("="*70)
    print(f"  Total 1-minute bars: {len(df_1min)}")
    print(f"  Date range: {df_1min['time'].min()} to {df_1min['time'].max()}")
    print(f"  Features: {len([c for c in df_1min.columns if c not in ['time', 'target']])}")
    
    return {
        'df': df_1min,
        'balance_info': balance_info,
        'balanced_data': balanced_data,
        'columns': {
            'price': price_col,
            'high': high_col,
            'low': low_col,
            'open': open_col,
            'volume': volume_col
        }
    }


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Transform 1-second options data to 1-minute bars')
    parser.add_argument('input', type=str, help='Input CSV file or directory')
    parser.add_argument('--output', type=str, default=None, help='Output CSV file')
    parser.add_argument('--no-balance', action='store_true', help='Skip class balancing')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    result = transform_options_data(
        input_path=args.input,
        output_path=args.output,
        balance_classes=not args.no_balance,
        seed=args.seed
    )
