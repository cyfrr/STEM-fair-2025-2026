"""
Preprocessing module for cryptocurrency trading data.

Features:
- Data download from ccxt (Binance BTC/USDT, 5000+ minutes)
- Log Returns, RSI, Volatility, VWAP Distance, Bollinger Band Width
- Bi-directional labeling: Long (+threshold) and Short (-threshold)
- StandardScaler + PCA dimensionality reduction
- Sliding window sequence creation
- 50/50 class rebalancing via undersampling

Author: Quantitative Python Developer
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from typing import Tuple, Dict, Optional
from datetime import datetime, timedelta
import warnings

# =============================================================================
# CONSTANTS
# =============================================================================

SEED = 42
N_PCA_COMPONENTS = 6
RSI_PERIOD = 14
VOLATILITY_PERIOD = 20
BB_PERIOD = 20             # Bollinger Band period
VWAP_PERIOD = 20           # VWAP rolling period

# Tuned for ~46% baseline win rate on BTC data
DEFAULT_THRESHOLD = 0.0014  # 0.14% price change target
DEFAULT_WINDOW = 50         # 50-bar lookahead
DEFAULT_SEQ_LEN = 60        # 60-step sequences


# =============================================================================
# DATA DOWNLOAD
# =============================================================================

def download_data(
    symbol: str = 'BTC/USD',
    days: int = 7,
    timeframe: str = '1m',
    cache_dir: str = 'data',
    force_download: bool = False
) -> pd.DataFrame:
    """
    Download cryptocurrency OHLCV data via ccxt with proper pagination.
    
    Logic Proof:
    ------------
    Kraken returns max 720 bars per request. To get more:
    1. Fetch most recent 720 bars
    2. Take the OLDEST timestamp from that batch
    3. Use it as 'since' parameter for next request
    4. Repeat until we have enough data or hit exchange limits
    
    Args:
        symbol: Trading pair (e.g., 'BTC/USD', 'ETH/USD')
        days: Target number of days to fetch
        timeframe: Candle timeframe (default '1m')
        cache_dir: Directory to save/load cached data (default 'data')
        force_download: If True, start fresh (default False)
        
    Returns:
        DataFrame with columns: time, open, high, low, close, volume
    """
    import ccxt
    import time as time_module
    
    # Ensure cache directory exists
    os.makedirs(cache_dir, exist_ok=True)
    
    # Cache file (accumulates over time)
    safe_symbol = symbol.replace('/', '_')
    cache_file = os.path.join(cache_dir, f"{safe_symbol}_{timeframe}.csv")
    
    # Calculate how many bars we need
    timeframe_minutes = {'1m': 1, '5m': 5, '15m': 15, '1h': 60, '4h': 240, '1d': 1440}
    tf_mins = timeframe_minutes.get(timeframe, 1)
    target_bars = (days * 24 * 60) // tf_mins
    
    # Load existing cached data - return early if sufficient
    if not force_download and os.path.exists(cache_file):
        existing_df = pd.read_csv(cache_file, parse_dates=['time'])
        if len(existing_df) >= target_bars:
            print(f"  Using cached data: {len(existing_df)} bars")
            print(f"  Range: {existing_df['time'].min()} to {existing_df['time'].max()}")
            return existing_df.sort_values('time').reset_index(drop=True)
        else:
            print(f"  Cache has {len(existing_df)} bars, need {target_bars}. Fetching more...")
    else:
        existing_df = None
    
    # Need to fetch data
    batch_size = 720
    
    # Try exchanges - Bitstamp often has better historical data than Kraken for 1m
    exchanges_to_try = ['bitstamp', 'kraken']
    
    for exchange_id in exchanges_to_try:
        try:
            exchange = getattr(ccxt, exchange_id)({'enableRateLimit': True})
            print(f"  Using exchange: {exchange_id}")
            
            all_ohlcv = []
            
            # Start by fetching most recent data (no 'since' parameter)
            print(f"  Target: {target_bars} bars ({days} days of {timeframe} data)")
            print(f"  Fetching with pagination (720 bars/request)...")
            
            fetch_count = 0
            since_ts = None  # Start with most recent
            prev_oldest = None
            
            # For backwards pagination: calculate where to start
            # 'since' = timestamp to START from (going forward)
            # So to get older data, we need: since = oldest_we_have - (720 bars worth of time)
            one_batch_ms = batch_size * tf_mins * 60 * 1000
            
            while len(set(bar[0] for bar in all_ohlcv)) < target_bars:
                fetch_count += 1
                
                # Fetch with retry
                ohlcv = None
                for attempt in range(5):
                    try:
                        if since_ts is None:
                            # First request: get most recent
                            ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=batch_size)
                        else:
                            # Paginate: 'since' is START timestamp, returns data going FORWARD
                            ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=int(since_ts), limit=batch_size)
                        
                        time_module.sleep(2.0)  # Rate limit
                        break
                    except Exception as e:
                        err_str = str(e)
                        if 'Too many requests' in err_str or 'DDoS' in err_str or 'rate' in err_str.lower():
                            wait = 5 * (attempt + 1)
                            print(f"\n    Rate limited, waiting {wait}s...", end=" ", flush=True)
                            time_module.sleep(wait)
                        else:
                            if attempt == 4:
                                raise
                            time_module.sleep(2)
                
                if not ohlcv or len(ohlcv) == 0:
                    print(f"\n  No more data returned by exchange")
                    break
                
                # Get oldest timestamp from this batch
                batch_oldest = min(bar[0] for bar in ohlcv)
                
                # Check if we're making progress
                if prev_oldest is not None and batch_oldest >= prev_oldest:
                    print(f"\n  Reached exchange's historical data limit")
                    break
                
                all_ohlcv.extend(ohlcv)
                prev_oldest = batch_oldest
                
                # To go backwards: next 'since' = oldest - one_batch worth of time
                # This asks for data STARTING at (oldest - 720 bars), going forward 720 bars
                since_ts = batch_oldest - one_batch_ms
                
                # Progress
                unique_bars = len(set(bar[0] for bar in all_ohlcv))
                pct = min(100, (unique_bars / target_bars) * 100)
                print(f"\r    Request {fetch_count}: {unique_bars}/{target_bars} bars ({pct:.1f}%)", end="", flush=True)
                
                # Safety limit
                if fetch_count > 500:
                    print(f"\n  Hit request limit (500)")
                    break
            
            print()  # Newline after progress
            
            if all_ohlcv:
                # Build dataframe
                new_df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                new_df = new_df.drop_duplicates(subset='timestamp')
                new_df['time'] = pd.to_datetime(new_df['timestamp'], unit='ms', utc=True)
                new_df = new_df[['time', 'open', 'high', 'low', 'close', 'volume']]
                
                # Merge with existing cache
                if existing_df is not None and len(existing_df) > 0:
                    combined = pd.concat([existing_df, new_df], ignore_index=True)
                    combined = combined.drop_duplicates(subset='time')
                else:
                    combined = new_df
                
                combined = combined.sort_values('time').reset_index(drop=True)
                
                # Validate data integrity - check for cyclical/duplicate patterns
                if len(combined) > 100:
                    # Check for duplicate price sequences (indicates data loop bug)
                    price_hash = combined['close'].iloc[:100].values
                    for i in range(100, min(len(combined), 1000), 100):
                        segment = combined['close'].iloc[i:i+100].values
                        if len(segment) == 100 and np.allclose(price_hash, segment, rtol=1e-6):
                            print(f"  WARNING: Cyclical data detected at index {i}!")
                            print(f"  Data may be repeating. Check API pagination.")
                            break
                    
                    # Verify timestamps are continuous (no large gaps)
                    time_diff = combined['time'].diff().dropna()
                    median_gap = time_diff.median().total_seconds()
                    max_gap = time_diff.max().total_seconds()
                    if max_gap > median_gap * 100:
                        print(f"  WARNING: Large time gap detected: {max_gap/3600:.1f}h")
                
                # Save to cache
                combined.to_csv(cache_file, index=False)
                actual_days = (combined['time'].max() - combined['time'].min()).days
                print(f"  Total: {len(combined)} unique bars ({actual_days} days)")
                print(f"  Range: {combined['time'].min()} to {combined['time'].max()}")
                print(f"  Saved to {cache_file}")
                return combined
                
        except Exception as e:
            print(f"  {exchange_id} failed: {e}")
            continue
    
    # Fallback to cached data
    if existing_df is not None and len(existing_df) > 0:
        print(f"  Using cached data only ({len(existing_df)} bars)")
        return existing_df
    
    raise ValueError("All exchanges failed and no cached data available")


# =============================================================================
# TECHNICAL INDICATORS
# =============================================================================

def compute_log_returns(prices: np.ndarray) -> np.ndarray:
    """
    Compute log returns from price series.
    
    Logic Proof:
    ------------
    Log returns: r_t = ln(P_t / P_{t-1})
    - Approximately normally distributed
    - Additive across time periods
    - Better for large price changes
    
    Args:
        prices: Array of prices, shape (n,)
        
    Returns:
        Log returns, shape (n,), first value = 0
    """
    # Shape check: prices must be 1D with length > 0
    if len(prices) == 0:
        return np.array([], dtype=np.float64)
    
    log_prices = np.log(prices)
    log_returns = np.diff(log_prices, prepend=log_prices[0])
    log_returns[0] = 0.0
    return log_returns


def compute_rsi(prices: np.ndarray, period: int = RSI_PERIOD) -> np.ndarray:
    """
    Compute Relative Strength Index (RSI) using vectorized pandas EWM.
    
    Logic Proof:
    ------------
    RSI = 100 - (100 / (1 + RS))
    where RS = EWM(gains) / EWM(losses) over `period` bars.
    
    RSI ranges [0, 100]:
    - RSI > 70: Overbought
    - RSI < 30: Oversold
    
    Args:
        prices: Array of prices, shape (n,)
        period: RSI lookback period (default 14)
        
    Returns:
        RSI values, shape (n,), range [0, 100]
    """
    if len(prices) == 0:
        return np.array([], dtype=np.float64)
    
    # Vectorized using pandas
    price_series = pd.Series(prices)
    delta = price_series.diff()
    
    gains = delta.where(delta > 0, 0.0)
    losses = (-delta).where(delta < 0, 0.0)
    
    # Exponential weighted mean (Wilder's smoothing: alpha = 1/period)
    avg_gain = gains.ewm(alpha=1.0/period, min_periods=1, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1.0/period, min_periods=1, adjust=False).mean()
    
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    
    # Handle edge cases
    rsi = rsi.fillna(50.0)
    rsi = rsi.replace([np.inf, -np.inf], [100.0, 0.0])
    
    return rsi.values


def compute_volatility(prices: np.ndarray, period: int = VOLATILITY_PERIOD) -> np.ndarray:
    """
    Compute rolling volatility (standard deviation of log returns).
    
    Logic Proof:
    ------------
    Volatility = STD(log_returns) over rolling window.
    - Measures price uncertainty/risk
    - Scale-invariant (works for any price level)
    
    Args:
        prices: Array of prices, shape (n,)
        period: Rolling window period (default 20)
        
    Returns:
        Volatility values, shape (n,)
    """
    if len(prices) == 0:
        return np.array([], dtype=np.float64)
    
    log_returns = compute_log_returns(prices)
    
    # Vectorized: pandas rolling std replaces Python loop
    volatility = pd.Series(log_returns).rolling(
        window=period, min_periods=2
    ).std(ddof=1).fillna(0.0).values.astype(np.float64)
    
    return volatility


# =============================================================================
# FEATURE EXTRACTION
# =============================================================================

def compute_vwap_distance(df: pd.DataFrame, period: int = VWAP_PERIOD) -> np.ndarray:
    """
    Compute distance from VWAP (Volume Weighted Average Price).
    
    Logic Proof:
    ------------
    VWAP = cumsum(Price * Volume) / cumsum(Volume)
    Distance = (Close - VWAP) / VWAP
    
    Positive = price above VWAP (bullish)
    Negative = price below VWAP (bearish)
    
    Args:
        df: DataFrame with 'close' and 'volume' columns
        period: Rolling period for VWAP calculation
        
    Returns:
        VWAP distance as percentage, shape (n,)
    """
    close = df['close'].values
    volume = df['volume'].values
    
    # Vectorized: pandas rolling sum replaces Python loop
    pv = pd.Series(close * volume)
    v = pd.Series(volume)
    rolling_pv = pv.rolling(window=period, min_periods=1).sum()
    rolling_v = v.rolling(window=period, min_periods=1).sum()
    
    vwap = np.where(rolling_v > 0, rolling_pv / rolling_v, 0.0)
    vwap_dist = np.where(vwap > 0, (close - vwap) / vwap, 0.0).astype(np.float64)
    
    return vwap_dist


def compute_bollinger_width(prices: np.ndarray, period: int = BB_PERIOD) -> np.ndarray:
    """
    Compute Bollinger Band Width.
    
    Logic Proof:
    ------------
    BB Width = (Upper Band - Lower Band) / Middle Band
             = 4 * std / sma (for 2-std bands)
    
    High width = high volatility/opportunity
    Low width = consolidation/squeeze
    
    Args:
        prices: Close prices, shape (n,)
        period: Bollinger Band period (default 20)
        
    Returns:
        Bollinger width, shape (n,)
    """
    # Vectorized: pandas rolling mean/std replaces Python loop
    s = pd.Series(prices)
    sma = s.rolling(window=period, min_periods=2).mean()
    std = s.rolling(window=period, min_periods=2).std(ddof=1)
    
    bb_width = np.where(
        (sma > 0) & sma.notna() & std.notna(),
        (4 * std) / sma,
        0.0
    ).astype(np.float64)
    
    return bb_width


def extract_features(df: pd.DataFrame) -> np.ndarray:
    """
    Extract technical features from OHLCV data.
    
    Features (10 total):
    - OHLCV (5)
    - Log Returns (1)
    - RSI normalized (1)
    - Volatility (1)
    - VWAP Distance (1) - overbought/oversold signal
    - Bollinger Width (1) - volatility expansion/contraction
    
    Args:
        df: DataFrame with columns: open, high, low, close, volume
        
    Returns:
        Feature array, shape (n_samples, 10)
    """
    if len(df) == 0:
        raise ValueError("Empty DataFrame provided to extract_features")
    
    prices = df['close'].values
    
    log_returns = compute_log_returns(prices)
    rsi = compute_rsi(prices) / 100.0  # Normalize to [0, 1]
    volatility = compute_volatility(prices)
    vwap_dist = compute_vwap_distance(df)
    bb_width = compute_bollinger_width(prices)
    
    # Shape: (n_samples, 10)
    features = np.column_stack([
        df['open'].values,
        df['high'].values,
        df['low'].values,
        df['close'].values,
        df['volume'].values,
        log_returns,
        rsi,
        volatility,
        vwap_dist,
        bb_width
    ])
    
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features.astype(np.float64)


# =============================================================================
# LABELING
# =============================================================================

def generate_labels(
    df: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
    lookahead_bars: int = DEFAULT_WINDOW,
    direction: str = 'long'
) -> np.ndarray:
    """
    Generate bi-directional binary labels.
    
    Logic Proof:
    ------------
    For LONG: Label 1 if price goes UP by `threshold` within window
    For SHORT: Label 1 if price goes DOWN by `threshold` within window
    
    This enables two separate models for capturing both directions.
    
    Args:
        df: DataFrame with 'close', 'high', 'low' columns
        threshold: Price change threshold (e.g., 0.0025 for 0.25%)
        lookahead_bars: Maximum bars to look ahead (default 30)
        direction: 'long' or 'short'
        
    Returns:
        Binary labels, shape (n_samples,)
    """
    prices = df['close'].values
    highs = df['high'].values
    lows = df['low'].values
    n = len(prices)
    
    # Vectorized: forward-looking rolling max/min replaces nested Python loops.
    # Logic Proof:
    #   Reverse the series -> apply backward-looking rolling -> reverse back
    #   gives a forward-looking rolling window including current bar.
    #   Shift by -1 excludes the current bar (look ahead only from i+1).
    #   For bar i this yields max(highs[i+1:i+1+lookahead_bars]) or
    #   min(lows[i+1:i+1+lookahead_bars]), matching the original loop semantics.
    
    if direction == 'long':
        forward_max = pd.Series(highs[::-1]).rolling(
            window=lookahead_bars, min_periods=1
        ).max().values[::-1]
        # Shift by -1 to exclude current bar; last bar has no lookahead
        forward_max = np.append(forward_max[1:], -np.inf)
        targets = prices * (1 + threshold)
        labels = np.where(
            (prices > 0) & (forward_max >= targets), 1, 0
        ).astype(np.int32)
    else:  # short
        forward_min = pd.Series(lows[::-1]).rolling(
            window=lookahead_bars, min_periods=1
        ).min().values[::-1]
        forward_min = np.append(forward_min[1:], np.inf)
        targets = prices * (1 - threshold)
        labels = np.where(
            (prices > 0) & (forward_min <= targets), 1, 0
        ).astype(np.int32)
    
    return labels


# =============================================================================
# SCALING AND PCA
# =============================================================================

def apply_scaling_and_pca(
    X_train: np.ndarray,
    X_test: np.ndarray,
    n_components: int = N_PCA_COMPONENTS,
    random_state: int = SEED
) -> Tuple[np.ndarray, np.ndarray, StandardScaler, PCA]:
    """
    Apply StandardScaler followed by PCA.
    
    Args:
        X_train: Training features, shape (n_train, n_features)
        X_test: Testing features, shape (n_test, n_features)
        n_components: Number of PCA components (default 6)
        random_state: Random seed for PCA
        
    Returns:
        Tuple of (X_train_pca, X_test_pca, scaler, pca)
    """
    n_features = X_train.shape[1]
    if n_components > n_features:
        warnings.warn(f"n_components ({n_components}) > n_features ({n_features}), clamping")
        n_components = n_features
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    pca = PCA(n_components=n_components, random_state=random_state)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    
    return X_train_pca, X_test_pca, scaler, pca


# =============================================================================
# SLIDING WINDOWS
# =============================================================================

def create_sliding_windows(
    features: np.ndarray,
    labels: np.ndarray,
    window_size: int = DEFAULT_SEQ_LEN
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sliding window sequences from features and labels.
    
    Args:
        features: Feature array, shape (n_samples, n_features)
        labels: Label array, shape (n_samples,)
        window_size: Number of bars per window
        
    Returns:
        Tuple of (X_windows, y_windows) where:
        - X_windows: shape (n_windows, window_size, n_features)
        - y_windows: shape (n_windows,)
    """
    n_samples = len(features)
    
    if n_samples < window_size:
        raise ValueError(f"Not enough samples ({n_samples}) for window size ({window_size})")
    
    n_windows = n_samples - window_size + 1
    n_features = features.shape[1]
    
    # Vectorized: numpy stride_tricks replaces Python loop for sliding windows
    from numpy.lib.stride_tricks import as_strided
    
    feat_strides = features.strides  # (row_stride, col_stride)
    X_windows = as_strided(
        features,
        shape=(n_windows, window_size, n_features),
        strides=(feat_strides[0], feat_strides[0], feat_strides[1])
    ).copy().astype(np.float64)  # copy to own memory
    
    y_windows = labels[window_size - 1 : window_size - 1 + n_windows].astype(np.int32)
    
    return X_windows, y_windows


# =============================================================================
# REBALANCING
# =============================================================================

def rebalance_classes(
    X: np.ndarray,
    y: np.ndarray,
    random_state: int = SEED
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rebalance to 50/50 class split using undersampling.
    
    Logic Proof:
    ------------
    Class imbalance (e.g., 3% wins) causes models to predict majority class.
    Undersampling the majority class to match minority ensures balanced learning.
    
    Args:
        X: Features, shape (n_samples, ...) - can be 2D or 3D
        y: Labels, shape (n_samples,)
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (X_resampled, y_resampled) with 50/50 split
    """
    try:
        from imblearn.under_sampling import RandomUnderSampler
        
        original_shape = X.shape
        X_flat = X.reshape(X.shape[0], -1)
        
        rus = RandomUnderSampler(sampling_strategy=1.0, random_state=random_state)
        X_resampled, y_resampled = rus.fit_resample(X_flat, y)
        
        if len(original_shape) == 3:
            X_resampled = X_resampled.reshape(-1, original_shape[1], original_shape[2])
        
        return X_resampled, y_resampled
        
    except ImportError:
        # Manual fallback
        np.random.seed(random_state)
        
        win_idx = np.where(y == 1)[0]
        loss_idx = np.where(y == 0)[0]
        n_minority = min(len(win_idx), len(loss_idx))
        
        if n_minority == 0:
            warnings.warn("One class has 0 samples, cannot rebalance")
            return X, y
        
        if len(win_idx) < len(loss_idx):
            sampled_loss = np.random.choice(loss_idx, size=n_minority, replace=False)
            selected = np.concatenate([win_idx, sampled_loss])
        else:
            sampled_win = np.random.choice(win_idx, size=n_minority, replace=False)
            selected = np.concatenate([sampled_win, loss_idx])
        
        np.random.shuffle(selected)
        return X[selected], y[selected]


# =============================================================================
# TRAIN/TEST SPLIT
# =============================================================================

def split_train_test(
    features: np.ndarray,
    labels: np.ndarray,
    train_ratio: float = 0.7
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into train and test sets (temporal split, no shuffling).
    
    Args:
        features: Feature array, shape (n_samples, n_features)
        labels: Label array, shape (n_samples,)
        train_ratio: Fraction of data for training (default 0.7)
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    n = len(features)
    split_idx = int(n * train_ratio)
    
    return (
        features[:split_idx],
        features[split_idx:],
        labels[:split_idx],
        labels[split_idx:]
    )


# =============================================================================
# COMPLETE PIPELINE
# =============================================================================

def prepare_data(
    df: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
    lookahead_bars: int = DEFAULT_WINDOW,
    direction: str = 'long',
    n_components: int = N_PCA_COMPONENTS,
    seq_len: int = DEFAULT_SEQ_LEN,
    train_ratio: float = 0.7,
    rebalance: bool = True
) -> Dict:
    """
    Complete preprocessing pipeline for trading data.
    
    Pipeline:
    1. Extract features (OHLCV + technicals + VWAP dist + BB width)
    2. Generate bi-directional labels (long or short)
    3. Temporal train/test split
    4. StandardScaler + PCA (fit on train)
    5. Create sliding windows
    6. Rebalance training set to 50/50 (if enabled)
    
    Args:
        df: DataFrame with OHLCV data
        threshold: Price change threshold (default 0.25%)
        lookahead_bars: Max bars to look ahead (default 30)
        direction: 'long' or 'short'
        n_components: Number of PCA components (default 6)
        seq_len: Sequence length for windows (default 60)
        train_ratio: Train/test split ratio (default 0.7)
        rebalance: Whether to rebalance training set (default True)
        
    Returns:
        Dictionary with X_train, X_test, y_train, y_test, scaler, pca, metadata
    """
    # Step 1: Extract features (now includes VWAP dist & BB width)
    features = extract_features(df)
    
    # Step 2: Generate bi-directional labels
    labels = generate_labels(df, threshold=threshold, lookahead_bars=lookahead_bars, direction=direction)
    raw_win_rate = np.mean(labels)
    
    # Step 3: Train/test split (before scaling to prevent leakage)
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = split_train_test(
        features, labels, train_ratio=train_ratio
    )
    
    # Step 4: Scale and PCA
    X_train_pca, X_test_pca, scaler, pca = apply_scaling_and_pca(
        X_train_raw, X_test_raw, n_components=n_components
    )
    
    # Step 5: Create sliding windows
    X_train_win, y_train_win = create_sliding_windows(X_train_pca, y_train_raw, window_size=seq_len)
    X_test_win, y_test_win = create_sliding_windows(X_test_pca, y_test_raw, window_size=seq_len)
    
    # Step 6: Rebalance training set
    if rebalance:
        X_train_win, y_train_win = rebalance_classes(X_train_win, y_train_win)
    
    metadata = {
        'threshold': threshold,
        'lookahead_bars': lookahead_bars,
        'direction': direction,
        'n_components': n_components,
        'seq_len': seq_len,
        'train_ratio': train_ratio,
        'rebalanced': rebalance,
        'raw_win_rate': float(raw_win_rate),
        'n_train_samples': len(X_train_win),
        'n_test_samples': len(X_test_win),
        'train_win_rate': float(np.mean(y_train_win)),
        'test_win_rate': float(np.mean(y_test_win)),
        'pca_explained_variance': float(np.sum(pca.explained_variance_ratio_))
    }
    
    return {
        'X_train': X_train_win,
        'X_test': X_test_win,
        'y_train': y_train_win,
        'y_test': y_test_win,
        'scaler': scaler,
        'pca': pca,
        'metadata': metadata
    }
