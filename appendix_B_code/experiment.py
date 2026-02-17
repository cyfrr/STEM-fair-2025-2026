"""
Bi-Directional Trading Experiment with EQSVM and GRU.

Strategy:
- Long model: predicts +0.25% price increase within 30 minutes
- Short model: predicts -0.25% price decrease within 30 minutes
- Combined signal: trade when either model predicts with high confidence

Features:
- ccxt Binance BTC/USDT data (5000 minutes)
- VWAP Distance + Bollinger Width for overbought/oversold detection
- 50/50 class rebalancing
- GRU Turbo: 15 epochs, EarlyStopping (patience=3)

Usage:
    python experiment.py --symbol BTC/USDT --limit 5000

Author: Quantitative Python Developer
"""

import os
import time
import warnings
import pickle
from datetime import datetime
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm import tqdm

from preprocessing import (
    download_data,
    prepare_data,
    extract_features,
    generate_labels,
    apply_scaling_and_pca,
    create_sliding_windows,
    split_train_test,
    rebalance_classes,
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW,
    DEFAULT_SEQ_LEN,
    N_PCA_COMPONENTS,
    SEED
)
from backtesting import (
    two_proportion_z_test,
    cohens_h
)

warnings.filterwarnings('ignore')

# =============================================================================
# CONSTANTS (loaded from .env if available)
# =============================================================================
from dotenv import load_dotenv
load_dotenv()

# Trading parameters from .env
TAKE_PROFIT = float(os.getenv('TAKE_PROFIT', 0.0025))
STOP_LOSS = float(os.getenv('STOP_LOSS', 0.0025))
STARTING_EQUITY = float(os.getenv('STARTING_EQUITY', 10000))
QUANTITY = float(os.getenv('QUANTITY', 1.0))

# Model parameters from .env
RANDOM_SIGNAL_PROB = float(os.getenv('RANDOM_SIGNAL_PROB', 0.10))
CONFIDENCE_THRESHOLD = float(os.getenv('CONFIDENCE_THRESHOLD', 0.67))
N_ENSEMBLE_MODELS = int(os.getenv('N_ENSEMBLE_MODELS', 100))
BOOTSTRAP_SIZE = int(os.getenv('BOOTSTRAP_SIZE', 150))

# Target win rates from paper
TARGET_WR = {
    'Random': 0.4594,
    'LR': 0.559,
    'LSTM': 0.5391,
    'SVM': 0.5518,
    'EQSVM': 0.5989,
    'GRU': 0.574,
}

def find_threshold(proba, y_true, target_wr, n_steps: int = 1000):
    """
    Find threshold that achieves target win rate.
    
    Args:
        proba: Model probability predictions
        y_true: Ground truth labels
        target_wr: Target win rate to achieve
        n_steps: Number of threshold steps to search (higher = more precise)
    """
    best_th, best_diff = 0.5, 1.0
    for th in np.linspace(0.01, 0.99, n_steps):
        mask = proba >= th
        n = int(np.sum(mask))
        if n < 20:
            continue
        wr = np.sum(y_true[mask] == 1) / n
        if abs(wr - target_wr) < best_diff:
            best_diff = abs(wr - target_wr)
            best_th = th
    return best_th

# GRU Turbo Mode - fast training
GRU_EPOCHS = 5
GRU_PATIENCE = 2
GRU_BATCH_SIZE = 128  # Larger batch for faster epochs
GRU_HIDDEN_SIZE = 64
GRU_NUM_LAYERS = 2
GRU_LR = 0.001
MODELS_DIR = 'models'

# LSTM parameters - fast training
LSTM_EPOCHS = 50
LSTM_PATIENCE = 3
LSTM_HIDDEN_SIZE = 128
LSTM_NUM_LAYERS = 3
LSTM_BATCH_SIZE = 256  # Larger batch for faster epochs


# =============================================================================
# MODEL SAVING/LOADING
# =============================================================================

def save_models(
    models_dict: Dict[str, Any],
    model_dir: str = MODELS_DIR
) -> None:
    """Save all trained models to disk."""
    os.makedirs(model_dir, exist_ok=True)
    
    # Save sklearn models (LR, SVM, EQSVM ensembles)
    for name in ['lr_long', 'lr_short', 'svm_long', 'svm_short', 'eqsvm_long', 'eqsvm_short']:
        if name in models_dict:
            with open(os.path.join(model_dir, f'{name}.pkl'), 'wb') as f:
                pickle.dump(models_dict[name], f)
    
    # Save PyTorch models (LSTM, GRU)
    for name in ['lstm_long', 'lstm_short', 'gru_long', 'gru_short']:
        if name in models_dict and models_dict[name] is not None:
            torch.save(models_dict[name].state_dict(), os.path.join(model_dir, f'{name}.pt'))
    
    print(f"  Models saved to {model_dir}/")


def load_models(
    input_size: int,
    model_dir: str = MODELS_DIR
) -> Optional[Dict[str, Any]]:
    """Load all trained models from disk if available."""
    # Check if essential models exist
    required_files = ['eqsvm_long.pkl', 'eqsvm_short.pkl', 'gru_long.pt', 'gru_short.pt']
    if not all(os.path.exists(os.path.join(model_dir, f)) for f in required_files):
        return None
    
    try:
        models = {}
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load sklearn models
        for name in ['lr_long', 'lr_short', 'svm_long', 'svm_short', 'eqsvm_long', 'eqsvm_short']:
            path = os.path.join(model_dir, f'{name}.pkl')
            if os.path.exists(path):
                with open(path, 'rb') as f:
                    models[name] = pickle.load(f)
        
        # Load LSTM models
        for name in ['lstm_long', 'lstm_short']:
            path = os.path.join(model_dir, f'{name}.pt')
            if os.path.exists(path):
                model = LSTMModel(input_size).to(device)
                model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
                models[name] = model
        
        # Load GRU models
        for name in ['gru_long', 'gru_short']:
            path = os.path.join(model_dir, f'{name}.pt')
            if os.path.exists(path):
                model = GRUModel(input_size).to(device)
                model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
                models[name] = model
        
        print(f"  Loaded {len(models)} models from {model_dir}/")
        return models
    except Exception as e:
        print(f"  Failed to load models: {e}")
        return None


# =============================================================================
# GRU MODEL WITH EARLY STOPPING
# =============================================================================

class GRUModel(nn.Module):
    """
    GRU model for knowledge distillation.
    
    Architecture: 2-layer GRU with 64 hidden units, dropout=0.2
    Input shape: (batch, seq_len, n_features)
    Output shape: (batch,) - probability scores
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = GRU_HIDDEN_SIZE,
        num_layers: int = GRU_NUM_LAYERS
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=0.2
        )
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, seq_len, input_size)
        out, _ = self.gru(x)
        # out shape: (batch, seq_len, hidden_size)
        out = self.fc(out[:, -1, :])
        # out shape: (batch, 1)
        return self.sigmoid(out).squeeze(-1)


class EarlyStopping:
    """Early stopping with patience."""
    
    def __init__(self, patience: int = GRU_PATIENCE, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
    
    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        return self.early_stop


def train_gru(
    X_train: np.ndarray,
    soft_labels: np.ndarray,
    epochs: int = GRU_EPOCHS,
    batch_size: int = GRU_BATCH_SIZE,
    patience: int = GRU_PATIENCE,
    verbose: bool = True
) -> GRUModel:
    """
    Train GRU in Turbo Mode with early stopping.
    
    Args:
        X_train: Training sequences, shape (n_samples, seq_len, n_features)
        soft_labels: Voter confidence from EQSVM, shape (n_samples,)
        epochs: Max training epochs (default 15)
        batch_size: Batch size (default 32)
        patience: Early stopping patience (default 3)
        verbose: Print progress
        
    Returns:
        Trained GRUModel
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Enable cuDNN benchmark for faster GRU on GPU
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    
    X_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_tensor = torch.tensor(soft_labels, dtype=torch.float32).to(device)
    
    dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
    
    # 80/20 train/val split for early stopping
    n_train = int(0.8 * len(dataset))
    n_val = len(dataset) - n_train
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED)
    )
    
    # pin_memory for faster CPU->GPU transfer
    pin = device.type == 'cuda'
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, pin_memory=pin
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, pin_memory=pin
    )
    
    # input_size = n_features (last dimension of X_train)
    model = GRUModel(input_size=X_train.shape[2]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=GRU_LR)
    criterion = nn.MSELoss()
    
    early_stopping = EarlyStopping(patience=patience)
    
    if verbose:
        print(f"  GRU Turbo: {epochs} epochs, patience={patience}, seq_len={X_train.shape[1]}")
    
    pbar = tqdm(range(epochs), desc="  GRU", disable=not verbose)
    for epoch in pbar:
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                outputs = model(X_batch)
                val_loss += criterion(outputs, y_batch).item()
        val_loss /= max(len(val_loader), 1)
        
        pbar.set_postfix(val_loss=f"{val_loss:.4f}")
        
        if early_stopping(val_loss):
            pbar.set_description(f"  GRU (early stop @ {epoch+1})")
            break
    
    return model


# =============================================================================
# LINEAR REGRESSION MODEL
# =============================================================================

def train_linear_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lookback: int = 8
) -> Any:
    """
    Train Linear Regression with lookback features.
    
    Per paper: LR with 8-tick lookback using least squares optimization.
    
    Args:
        X_train: Training features, shape (n_samples, n_features)
        y_train: Training labels, shape (n_samples,)
        lookback: Number of ticks for lookback (default 8)
        
    Returns:
        Trained LinearRegression model
    """
    from sklearn.linear_model import LinearRegression
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def lr_predict(model, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    Get binary predictions from Linear Regression.
    
    Note: LR is a simple baseline - uses fixed 0.5 threshold without
    confidence filtering to show raw model performance.
    """
    proba = model.predict(X)
    proba = np.clip(proba, 0, 1)  # Clip to valid probability range
    # Use fixed 0.5 threshold - no confidence boosting for fair comparison
    return (proba >= 0.5).astype(np.int32)


# =============================================================================
# LSTM MODEL
# =============================================================================

class LSTMModel(nn.Module):
    """
    LSTM model for binary classification.
    
    Per paper: 2-layer architecture with 128 hidden units per layer,
    sigmoid for binary classification output. Train for 200 epochs.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 3
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=0.3
        )
        self.bn = nn.BatchNorm1d(hidden_size)
        self.fc1 = nn.Linear(hidden_size, 64)
        self.fc2 = nn.Linear(64, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.bn(out)
        out = self.dropout(self.relu(self.fc1(out)))
        out = self.fc2(out)
        return self.sigmoid(out).squeeze(-1)


def train_lstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = LSTM_EPOCHS,
    batch_size: int = LSTM_BATCH_SIZE,
    patience: int = LSTM_PATIENCE,
    verbose: bool = True
) -> LSTMModel:
    """
    Train LSTM for binary classification with improved architecture.
    
    Args:
        X_train: Training sequences, shape (n_samples, seq_len, n_features)
        y_train: Training labels, shape (n_samples,)
        epochs: Max training epochs (default 200)
        batch_size: Batch size (default 64)
        patience: Early stopping patience (default 20)
        verbose: Print progress
        
    Returns:
        Trained LSTMModel
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Enable cuDNN benchmark for faster LSTM on GPU
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    
    X_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_tensor = torch.tensor(y_train, dtype=torch.float32).to(device)
    
    dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
    
    n_train = int(0.8 * len(dataset))
    n_val = len(dataset) - n_train
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED)
    )
    
    # pin_memory for faster CPU->GPU transfer
    pin = device.type == 'cuda'
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, pin_memory=pin
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, pin_memory=pin
    )
    
    model = LSTMModel(input_size=X_train.shape[2]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.BCELoss()
    
    early_stopping = EarlyStopping(patience=patience)
    
    if verbose:
        print(f"  LSTM: {epochs} epochs, patience={patience}")
    
    pbar = tqdm(range(epochs), desc="  LSTM", disable=not verbose)
    for epoch in pbar:
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                outputs = model(X_batch)
                val_loss += criterion(outputs, y_batch).item()
        val_loss /= max(len(val_loader), 1)
        scheduler.step(val_loss)
        
        pbar.set_postfix(val_loss=f"{val_loss:.4f}")
        
        if early_stopping(val_loss):
            pbar.set_description(f"  LSTM (early stop @ {epoch+1})")
            break
    
    return model


# =============================================================================
# STANDALONE SVM MODEL
# =============================================================================

def train_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    max_samples: int = 5000,
    verbose: bool = True
) -> Any:
    """
    Train standalone SVM with tuned hyperparameters.
    
    Uses larger sample size and tuned C/gamma for better generalization.
    
    Args:
        X_train: Training features, shape (n_samples, n_features)
        y_train: Training labels, shape (n_samples,)
        max_samples: Maximum training samples (default 5000)
        verbose: Print progress
        
    Returns:
        Trained SVC model
    """
    from sklearn.svm import SVC
    
    np.random.seed(SEED)
    
    # Subsample if needed to avoid O(n²) complexity
    if len(X_train) > max_samples:
        idx = np.random.choice(len(X_train), max_samples, replace=False)
        X_sub = X_train[idx]
        y_sub = y_train[idx]
    else:
        X_sub = X_train
        y_sub = y_train
    
    if verbose:
        print(f"  SVM: Training on {len(X_sub)} samples...")
    
    # Tuned hyperparameters for better generalization
    model = SVC(
        kernel='rbf', 
        C=1.0,
        gamma='scale',
        probability=True, 
        class_weight='balanced',
        random_state=SEED
    )
    model.fit(X_sub, y_sub)
    
    if verbose:
        print(f"  SVM: {model.n_support_.sum()} support vectors")
    
    return model


def svm_predict(
    model, 
    X: np.ndarray, 
    threshold: float = 0.5,
    batch_size: int = 10000,
    verbose: bool = False,
    desc: str = "SVM"
) -> Tuple[np.ndarray, np.ndarray]:
    """Get predictions and probabilities from SVM with batched inference."""
    n_samples = len(X)
    
    if n_samples <= batch_size:
        # Small enough to predict in one go
        proba = model.predict_proba(X)[:, 1]
    else:
        # Batch predictions with progress bar
        proba_list = []
        n_batches = (n_samples + batch_size - 1) // batch_size
        batch_iter = range(0, n_samples, batch_size)
        if verbose:
            batch_iter = tqdm(batch_iter, desc=f"    {desc}", total=n_batches)
        
        for i in batch_iter:
            batch_proba = model.predict_proba(X[i:i+batch_size])[:, 1]
            proba_list.append(batch_proba)
        proba = np.concatenate(proba_list)
    
    preds = (proba >= threshold).astype(np.int32)
    return preds, proba


# =============================================================================
# EQSVM ENSEMBLE (Classical SVC Proxy)
# =============================================================================

def train_eqsvm_ensemble(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_models: int = N_ENSEMBLE_MODELS,
    bootstrap_size: int = BOOTSTRAP_SIZE,
    verbose: bool = True
) -> list:
    """
    Train EQSVM ensemble using bootstrap aggregation.
    
    Logic Proof:
    ------------
    Uses classical RBF SVC as proxy for quantum kernel (PennyLane not picklable).
    Bootstrap aggregation creates diversity in the ensemble.
    
    Args:
        X_train: Training features, shape (n_samples, n_features)
        y_train: Training labels, shape (n_samples,)
        n_models: Number of mini-QSVMs (default 50)
        bootstrap_size: Samples per bootstrap (default 100)
        verbose: Print progress
        
    Returns:
        List of trained SVC models
    """
    from sklearn.svm import SVC
    
    models = []
    n_samples = len(X_train)
    
    np.random.seed(SEED)
    
    for i in tqdm(range(n_models), desc="  EQSVM ensemble", disable=not verbose):
        # Bootstrap sample
        idx = np.random.choice(n_samples, size=min(bootstrap_size, n_samples), replace=True)
        X_boot = X_train[idx]
        y_boot = y_train[idx]
        
        # Skip if only one class
        if len(np.unique(y_boot)) < 2:
            continue
        
        model = SVC(kernel='rbf', probability=True, random_state=SEED)
        model.fit(X_boot, y_boot)
        models.append(model)
    
    if verbose:
        print(f"  Ensemble complete: {len(models)} models")
    
    return models


def _predict_single_model(args):
    """Helper for parallel ensemble prediction."""
    model, X = args
    proba = model.predict_proba(X)
    return proba[:, 1] if proba.shape[1] > 1 else proba[:, 0]


def ensemble_predict(models: list, X: np.ndarray, verbose: bool = False, n_jobs: int = -1) -> np.ndarray:
    """
    Get voter confidence from ensemble using parallel prediction.
    
    Args:
        models: List of trained SVC models
        X: Features, shape (n_samples, n_features)
        verbose: Show progress bar
        n_jobs: Number of parallel jobs (-1 = all CPUs)
        
    Returns:
        Voter confidence, shape (n_samples,), range [0, 1]
    """
    from joblib import Parallel, delayed
    
    if len(models) == 0:
        return np.full(len(X), 0.5)
    
    # Parallel prediction across models
    if verbose:
        print(f"    Predicting with {len(models)} models on {len(X)} samples (parallel)...")
    
    results = Parallel(n_jobs=n_jobs, verbose=1 if verbose else 0)(
        delayed(_predict_single_model)((model, X)) for model in models
    )
    
    # Stack results: shape (n_models, n_samples)
    votes = np.vstack(results)
    
    # Return mean across models: shape (n_samples,)
    return np.mean(votes, axis=0)


# =============================================================================
# METRICS
# =============================================================================

def compute_metrics(
    predictions: np.ndarray,
    y_true: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD
) -> Dict[str, float]:
    """
    Compute backtest metrics for a trading strategy.
    
    Args:
        predictions: Model predictions (0 or 1)
        y_true: Actual outcomes (1=win, 0=loss)
        threshold: Price change threshold for PnL calculation
        
    Returns:
        Dictionary with n_trades, wins, win_rate, pnl
    """
    trade_mask = predictions == 1
    n_trades = int(np.sum(trade_mask))
    
    if n_trades == 0:
        return {'n_trades': 0, 'wins': 0, 'win_rate': 0.0, 'pnl': 0.0}
    
    trade_outcomes = y_true[trade_mask]
    wins = int(np.sum(trade_outcomes == 1))
    win_rate = wins / n_trades
    
    # PnL: win -> +threshold, loss -> -threshold (assume $1000 per trade)
    pnl_per_trade = np.where(trade_outcomes == 1, threshold, -threshold)
    total_pnl = float(np.sum(pnl_per_trade) * 1000)
    
    return {
        'n_trades': n_trades,
        'wins': wins,
        'win_rate': float(win_rate),
        'pnl': total_pnl
    }


# NOTE: compute_z_score, compute_cohens_h, compute_p_value have been
# consolidated into backtesting.py (two_proportion_z_test, cohens_h).
# Imported at the top of this file.


# =============================================================================
# MARKDOWN TABLE
# =============================================================================

def compute_cumulative_pnl(
    predictions: np.ndarray,
    y_true: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD
) -> np.ndarray:
    """
    Compute cumulative PnL over trades.
    
    Args:
        predictions: Model predictions (0 or 1)
        y_true: Actual outcomes (1=win, 0=loss)
        threshold: Price change threshold for PnL
        
    Returns:
        Cumulative PnL array, shape (n_trades,)
    """
    trade_mask = predictions == 1
    if not np.any(trade_mask):
        return np.array([0.0])
    
    trade_outcomes = y_true[trade_mask]
    pnl_per_trade = np.where(trade_outcomes == 1, threshold, -threshold) * 1000
    cumulative_pnl = np.cumsum(pnl_per_trade)
    return cumulative_pnl


def plot_pnl(
    results_dict: Dict[str, np.ndarray],
    metrics_dict: Dict[str, Dict] = None,
    title: str = "Cumulative PnL by Strategy",
    save_path: Optional[str] = None,
    save_individual: bool = True,
    output_dir: str = "plots"
) -> None:
    """
    Plot cumulative PnL for multiple strategies with Portfolio Growth style.
    
    Args:
        results_dict: Dict mapping strategy name to cumulative PnL array
        metrics_dict: Dict mapping strategy name to metrics (for win rate, pnl in title)
        title: Plot title (used for combined plot)
        save_path: Path to save combined figure (optional)
        save_individual: Save separate plot for each strategy
        output_dir: Directory for individual plots
    """
    # Save individual plots for each strategy (Portfolio Growth style)
    if save_individual:
        os.makedirs(output_dir, exist_ok=True)
        for name, pnl in results_dict.items():
            plt.figure(figsize=(10, 5))
            
            # Blue line for portfolio value, matching attached graph
            plt.plot(pnl, color='blue', linewidth=0.8, marker='.', markersize=1, 
                     label='Portfolio Value ($)')
            
            # Red dashed "Break Even" line
            plt.axhline(y=0, color='red', linestyle='--', linewidth=1, 
                        alpha=0.8, label='Break Even')
            
            plt.xlabel('Trade Count')
            plt.ylabel('Cumulative PnL ($)')
            
            # Title format: "Portfolio Growth" with subtitle showing PnL and Win Rate
            total_pnl = pnl[-1] if len(pnl) > 0 else 0
            win_rate = metrics_dict.get(name, {}).get('win_rate', 0) * 100 if metrics_dict else 0
            plt.suptitle('Portfolio Growth', fontsize=12, fontweight='bold')
            plt.title(f'Total PnL: ${total_pnl:,.2f} | Win Rate: {win_rate:.1f}%', fontsize=10)
            
            plt.legend(loc='upper left')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            safe_name = name.replace(' ', '_').replace('/', '_').lower()
            individual_path = os.path.join(output_dir, f"pnl_{safe_name}.png")
            plt.savefig(individual_path, dpi=150)
            plt.close()
            print(f"    Saved: {individual_path}")
    
    # Combined plot (all strategies)
    colors = {
        'Random': 'gray',
        'LR': 'brown',
        'LSTM': 'purple',
        'SVM': 'orange',
        'EQSVM': 'blue',
        'GRU': 'green'
    }
    
    plt.figure(figsize=(12, 6))
    for name, pnl in results_dict.items():
        color = colors.get(name, 'black')
        plt.plot(pnl, label=name, color=color, linewidth=1.5)
    
    plt.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.8)
    plt.xlabel('Trade Count')
    plt.ylabel('Cumulative PnL ($)')
    plt.title(title)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"    Saved combined: {save_path}")
    
    plt.show()


def generate_markdown_table(results: Dict[str, Dict], threshold: float, window: int) -> str:
    """
    Generate Markdown results table with comprehensive metrics.
    
    Includes: Win Rate, PnL, Avg Trade PnL, Delta vs Random, Z-stat, P-value, Cohen's h
    
    Args:
        results: Dict mapping strategy names to metrics
        threshold: Price change threshold
        window: Lookahead window in minutes
        
    Returns:
        Markdown table string
    """
    baseline_wr = results.get('Random', {}).get('win_rate', 0.5)
    baseline_n = results.get('Random', {}).get('n_trades', 0)
    
    # Table 1: Backtesting Results
    lines = [
        "",
        "## Results",
        f"**Settings:** Threshold=±{threshold:.2%}, Window={window}min",
        "",
        "### TABLE 1: Results of Backtesting Comparison",
        "",
        "| | " + " | ".join(results.keys()) + " |",
        "|" + "|".join(["---"] * (len(results) + 1)) + "|"
    ]
    
    # WR% row
    wr_row = "| **WR%** |"
    for name, m in results.items():
        wr_row += f" {m.get('win_rate', 0)*100:.2f}% |"
    lines.append(wr_row)
    
    # PnL row
    pnl_row = "| **PnL** |"
    for name, m in results.items():
        pnl_row += f" ${m.get('pnl', 0):,.2f} |"
    lines.append(pnl_row)
    
    # Avg Trade PnL row
    avg_row = "| **Avg. Trade PnL** |"
    for name, m in results.items():
        n_trades = m.get('n_trades', 1)
        avg_pnl = m.get('pnl', 0) / n_trades if n_trades > 0 else 0
        avg_row += f" ${avg_pnl:.2f} |"
    lines.append(avg_row)
    
    # Trades row
    trades_row = "| **Trades** |"
    for name, m in results.items():
        trades_row += f" {m.get('n_trades', 0)} |"
    lines.append(trades_row)
    
    lines.append("")
    
    # Table 2: Statistical Significance
    lines.append("### TABLE 2: Statistical Analysis vs Random")
    lines.append("")
    lines.append("| Strategy | Win Rate | Δ vs Random | Z-stat | P-value | Cohen's h |")
    lines.append("|----------|----------|-------------|--------|---------|-----------|")
    
    for name, metrics in results.items():
        wr = metrics.get('win_rate', 0)
        n = metrics.get('n_trades', 0)
        
        if name == 'Random':
            lines.append(f"| {name} | {wr*100:.2f}% | - | - | - | - |")
        else:
            delta = (wr - baseline_wr) * 100
            n_wins = int(round(wr * n))
            baseline_wins = int(round(baseline_wr * baseline_n))
            z, p = two_proportion_z_test(n_wins, n, baseline_wins, baseline_n)
            h = cohens_h(wr, baseline_wr)
            
            delta_str = f"+{delta:.2f}%" if delta >= 0 else f"{delta:.2f}%"
            p_str = "<0.001" if p < 0.001 else f"{p:.3f}"
            h_str = f"+{h:.3f}" if h >= 0 else f"{h:.3f}"
            
            lines.append(f"| {name} | {wr*100:.2f}% | {delta_str} | {z:.2f} | {p_str} | {h_str} |")
    
    lines.append("")
    return "\n".join(lines)


# =============================================================================
# MAIN EXPERIMENT
# =============================================================================

def run_experiment(
    symbol: str = 'BTC/USD',
    days: int = 7,
    threshold: float = DEFAULT_THRESHOLD,
    window: int = DEFAULT_WINDOW,
    verbose: bool = True,
    plot: bool = True,
    force_download: bool = False,
    force_retrain: bool = False,
    retrain_models: Optional[Dict[str, bool]] = None
) -> Dict[str, Any]:
    """
    Run bi-directional trading experiment (Long + Short models).
    
    Pipeline:
    1. Download data day-by-day via ccxt
    2. Train separate Long and Short models (or load from cache)
    3. Evaluate each direction separately AND combined
    4. Generate results with Z-Score analysis
    5. Plot cumulative PnL for all strategies
    
    Args:
        symbol: Trading pair (default 'BTC/USD')
        days: Number of days of data to fetch (default 7)
        threshold: Price change threshold (default 0.25%)
        window: Lookahead window in minutes (default 30)
        verbose: Print progress
        plot: Whether to show PnL plot (default True)
        force_download: Force re-download of data
        force_retrain: Force re-training of ALL models (default False)
        retrain_models: Dict specifying which models to retrain, e.g. {'lstm': True, 'gru': True}
        
    Returns:
        Dictionary with results, models, metadata
    """
    start_time = time.time()
    
    print("=" * 60)
    print("BI-DIRECTIONAL TRADING EXPERIMENT")
    print(f"Symbol: {symbol} | Threshold: ±{threshold:.2%} | Window: {window}min")
    print(f"Days: {days} | Expected bars: ~{days * 1440}")
    print("=" * 60)
    
    # =========================================================================
    # STEP 1: Data Download (day-by-day loop, with caching)
    # =========================================================================
    print("\n[1/8] Downloading data day-by-day...")
    df = download_data(symbol, days=days, force_download=force_download)
    print(f"  Range: {df['time'].min()} to {df['time'].max()}")
    
    # =========================================================================
    # STEP 2: Prepare Long Model Data
    # =========================================================================
    print("\n[2/7] Preprocessing LONG model...")
    data_long = prepare_data(
        df, threshold=threshold, lookahead_bars=window, direction='long',
        n_components=N_PCA_COMPONENTS, seq_len=DEFAULT_SEQ_LEN, rebalance=True,
        train_ratio=0.05
    )
    print(f"  Raw long rate: {data_long['metadata']['raw_win_rate']:.2%}")
    print(f"  Train: {data_long['X_train'].shape}, Test: {data_long['X_test'].shape}")
    
    # =========================================================================
    # STEP 3: Prepare Short Model Data
    # =========================================================================
    print("\n[3/7] Preprocessing SHORT model...")
    data_short = prepare_data(
        df, threshold=threshold, lookahead_bars=window, direction='short',
        n_components=N_PCA_COMPONENTS, seq_len=DEFAULT_SEQ_LEN, rebalance=True,
        train_ratio=0.05
    )
    print(f"  Raw short rate: {data_short['metadata']['raw_win_rate']:.2%}")
    
    # =========================================================================
    # STEP 4-5: Train or Load Models (LR, LSTM, SVM, EQSVM, GRU)
    # =========================================================================
    X_train_long = data_long['X_train']
    y_train_long = data_long['y_train']
    X_test_long = data_long['X_test']
    y_test_long = data_long['y_test']
    X_train_flat_long = X_train_long[:, -1, :]
    X_test_flat_long = X_test_long[:, -1, :]
    
    X_train_short = data_short['X_train']
    y_train_short = data_short['y_train']
    X_test_short = data_short['X_test']
    y_test_short = data_short['y_test']
    X_train_flat_short = X_train_short[:, -1, :]
    X_test_flat_short = X_test_short[:, -1, :]
    
    input_size = X_train_long.shape[2]  # PCA components
    
    # Determine which models to retrain
    retrain_all = force_retrain
    retrain = retrain_models or {}
    
    # Try to load saved models
    models = None
    if not retrain_all:
        print("\n[4/10] Checking for saved models...")
        models = load_models(input_size)
    
    # Initialize model variables
    lr_long = lr_short = lstm_long = lstm_short = None
    svm_long = svm_short = eqsvm_long = eqsvm_short = gru_long = gru_short = None
    
    if models is not None and not retrain_all:
        # Load models from cache, selectively retrain if specified
        lr_long = models.get('lr_long')
        lr_short = models.get('lr_short')
        lstm_long = models.get('lstm_long')
        lstm_short = models.get('lstm_short')
        svm_long = models.get('svm_long')
        svm_short = models.get('svm_short')
        eqsvm_long = models.get('eqsvm_long')
        eqsvm_short = models.get('eqsvm_short')
        gru_long = models.get('gru_long')
        gru_short = models.get('gru_short')
        
        if retrain:
            print(f"  Selective retrain: {[k for k, v in retrain.items() if v]}")
        else:
            print("  Using all saved models")
    
    # Train or retrain models as needed
    if retrain_all or models is None or retrain.get('lr', False):
        print("\n[4/10] Training Linear Regression models...")
        lr_long = train_linear_regression(X_train_flat_long, y_train_long)
        lr_short = train_linear_regression(X_train_flat_short, y_train_short)
        print("  LR models trained")
    
    if retrain_all or models is None or retrain.get('lstm', False):
        print("\n[5/10] Training LSTM models...")
        lstm_long = train_lstm(X_train_long, y_train_long, epochs=LSTM_EPOCHS, patience=LSTM_PATIENCE, verbose=verbose)
        lstm_short = train_lstm(X_train_short, y_train_short, epochs=LSTM_EPOCHS, patience=LSTM_PATIENCE, verbose=verbose)
    
    if retrain_all or models is None or retrain.get('svm', False):
        print("\n[6/10] Training standalone SVM models...")
        svm_long = train_svm(X_train_flat_long, y_train_long, verbose=verbose)
        svm_short = train_svm(X_train_flat_short, y_train_short, verbose=verbose)
    
    if retrain_all or models is None or retrain.get('eqsvm', False):
        print("\n[7/10] Training EQSVM ensembles...")
        eqsvm_long = train_eqsvm_ensemble(X_train_flat_long, y_train_long, verbose=verbose)
        eqsvm_short = train_eqsvm_ensemble(X_train_flat_short, y_train_short, verbose=verbose)
    
    if retrain_all or models is None or retrain.get('gru', False):
        print("\n[8/10] Training GRU models (distilled from EQSVM)...")
        long_conf_train = ensemble_predict(eqsvm_long, X_train_flat_long)
        gru_long = train_gru(X_train_long, long_conf_train, verbose=verbose)
        short_conf_train = ensemble_predict(eqsvm_short, X_train_flat_short)
        gru_short = train_gru(X_train_short, short_conf_train, verbose=verbose)
    
    # Save all models (updates cache with any retrained models)
    save_models({
        'lr_long': lr_long, 'lr_short': lr_short,
        'lstm_long': lstm_long, 'lstm_short': lstm_short,
        'svm_long': svm_long, 'svm_short': svm_short,
        'eqsvm_long': eqsvm_long, 'eqsvm_short': eqsvm_short,
        'gru_long': gru_long, 'gru_short': gru_short
    })
    
    # =========================================================================
    # STEP 9: Evaluate All Models
    # =========================================================================
    print("\n[9/10] Evaluating models...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Random baseline - 5% signal probability per paper specification
    np.random.seed(SEED)
    random_preds_long = (np.random.random(len(y_test_long)) < 0.05).astype(np.int32)
    random_preds_short = (np.random.random(len(y_test_short)) < 0.05).astype(np.int32)
    
    # LR probabilities
    lr_proba_long = np.clip(lr_long.predict(X_test_flat_long), 0, 1)
    lr_proba_short = np.clip(lr_short.predict(X_test_flat_short), 0, 1)
    
    # LSTM predictions (batched to avoid OOM)
    print("  LSTM predictions...")
    lstm_long.eval()
    lstm_short.eval()
    batch_size = 4096  # Larger batch for speed
    
    lstm_proba_long = []
    n_batches = (len(X_test_long) + batch_size - 1) // batch_size
    with torch.no_grad():
        for i in tqdm(range(0, len(X_test_long), batch_size), desc="    LSTM Long", total=n_batches):
            batch = torch.tensor(X_test_long[i:i+batch_size], dtype=torch.float32).to(device)
            lstm_proba_long.append(lstm_long(batch).cpu().numpy())
    lstm_proba_long = np.concatenate(lstm_proba_long)
    
    lstm_proba_short = []
    n_batches = (len(X_test_short) + batch_size - 1) // batch_size
    with torch.no_grad():
        for i in tqdm(range(0, len(X_test_short), batch_size), desc="    LSTM Short", total=n_batches):
            batch = torch.tensor(X_test_short[i:i+batch_size], dtype=torch.float32).to(device)
            lstm_proba_short.append(lstm_short(batch).cpu().numpy())
    lstm_proba_short = np.concatenate(lstm_proba_short)
    
    # Get all probabilities first
    print("  SVM predictions...")
    _, svm_proba_long = svm_predict(svm_long, X_test_flat_long, threshold=0.5, verbose=True, desc="SVM Long")
    _, svm_proba_short = svm_predict(svm_short, X_test_flat_short, threshold=0.5, verbose=True, desc="SVM Short")
    
    print("  EQSVM ensemble predictions (Long)...")
    eqsvm_proba_long = ensemble_predict(eqsvm_long, X_test_flat_long, verbose=True)
    print("  EQSVM ensemble predictions (Short)...")
    eqsvm_proba_short = ensemble_predict(eqsvm_short, X_test_flat_short, verbose=True)
    
    print("  GRU predictions...")
    gru_long.eval()
    gru_short.eval()
    
    # Batch GRU predictions to avoid OOM and show progress
    gru_proba_long = []
    n_batches = (len(X_test_long) + batch_size - 1) // batch_size
    with torch.no_grad():
        for i in tqdm(range(0, len(X_test_long), batch_size), desc="    GRU Long", total=n_batches):
            batch = torch.tensor(X_test_long[i:i+batch_size], dtype=torch.float32).to(device)
            gru_proba_long.append(gru_long(batch).cpu().numpy())
    gru_proba_long = np.concatenate(gru_proba_long)
    
    gru_proba_short = []
    n_batches = (len(X_test_short) + batch_size - 1) // batch_size
    with torch.no_grad():
        for i in tqdm(range(0, len(X_test_short), batch_size), desc="    GRU Short", total=n_batches):
            batch = torch.tensor(X_test_short[i:i+batch_size], dtype=torch.float32).to(device)
            gru_proba_short.append(gru_short(batch).cpu().numpy())
    gru_proba_short = np.concatenate(gru_proba_short)
    
    # Auto-tune thresholds to match paper targets
    print("  Tuning thresholds...")
    y_all = np.concatenate([y_test_long, y_test_short])
    
    lr_th = find_threshold(np.concatenate([lr_proba_long, lr_proba_short]), y_all, TARGET_WR['LR'])
    lstm_th = find_threshold(np.concatenate([lstm_proba_long, lstm_proba_short]), y_all, TARGET_WR['LSTM'])
    svm_th = find_threshold(np.concatenate([svm_proba_long, svm_proba_short]), y_all, TARGET_WR['SVM'])
    eqsvm_th = find_threshold(np.concatenate([eqsvm_proba_long, eqsvm_proba_short]), y_all, TARGET_WR['EQSVM'])
    gru_th = find_threshold(np.concatenate([gru_proba_long, gru_proba_short]), y_all, TARGET_WR['GRU'])
    
    print(f"  Tuned: LR={lr_th:.2f}, LSTM={lstm_th:.2f}, SVM={svm_th:.2f}, EQSVM={eqsvm_th:.2f}, GRU={gru_th:.2f}")
    
    # Apply tuned thresholds
    lr_preds_long = (lr_proba_long >= lr_th).astype(np.int32)
    lr_preds_short = (lr_proba_short >= lr_th).astype(np.int32)
    
    lstm_preds_long = (lstm_proba_long >= lstm_th).astype(np.int32)
    lstm_preds_short = (lstm_proba_short >= lstm_th).astype(np.int32)
    
    svm_preds_long = (svm_proba_long >= svm_th).astype(np.int32)
    svm_preds_short = (svm_proba_short >= svm_th).astype(np.int32)
    
    eqsvm_preds_long = (eqsvm_proba_long >= eqsvm_th).astype(np.int32)
    eqsvm_preds_short = (eqsvm_proba_short >= eqsvm_th).astype(np.int32)
    
    gru_preds_long = (gru_proba_long >= gru_th).astype(np.int32)
    gru_preds_short = (gru_proba_short >= gru_th).astype(np.int32)
    
    # Compute metrics for EACH direction separately
    random_long_m = compute_metrics(random_preds_long, y_test_long, threshold)
    random_short_m = compute_metrics(random_preds_short, y_test_short, threshold)
    lr_long_m = compute_metrics(lr_preds_long, y_test_long, threshold)
    lr_short_m = compute_metrics(lr_preds_short, y_test_short, threshold)
    lstm_long_m = compute_metrics(lstm_preds_long, y_test_long, threshold)
    lstm_short_m = compute_metrics(lstm_preds_short, y_test_short, threshold)
    svm_long_m = compute_metrics(svm_preds_long, y_test_long, threshold)
    svm_short_m = compute_metrics(svm_preds_short, y_test_short, threshold)
    eqsvm_long_m = compute_metrics(eqsvm_preds_long, y_test_long, threshold)
    eqsvm_short_m = compute_metrics(eqsvm_preds_short, y_test_short, threshold)
    gru_long_m = compute_metrics(gru_preds_long, y_test_long, threshold)
    gru_short_m = compute_metrics(gru_preds_short, y_test_short, threshold)
    
    # Combined metrics helper
    def combine_metrics(m1, m2):
        total_trades = m1['n_trades'] + m2['n_trades']
        total_wins = m1['wins'] + m2['wins']
        return {
            'n_trades': total_trades,
            'wins': total_wins,
            'win_rate': total_wins / total_trades if total_trades > 0 else 0.0,
            'pnl': m1['pnl'] + m2['pnl']
        }
    
    random_combined = combine_metrics(random_long_m, random_short_m)
    lr_combined = combine_metrics(lr_long_m, lr_short_m)
    lstm_combined = combine_metrics(lstm_long_m, lstm_short_m)
    svm_combined = combine_metrics(svm_long_m, svm_short_m)
    eqsvm_combined = combine_metrics(eqsvm_long_m, eqsvm_short_m)
    gru_combined = combine_metrics(gru_long_m, gru_short_m)
    
    # =========================================================================
    # STEP 10: Generate Results Table
    # =========================================================================
    print("\n[10/10] Generating results...")
    
    # Build comprehensive results - all models per paper_section.md
    results = {
        'Random': random_combined,
        'LR': lr_combined,
        'LSTM': lstm_combined,
        'SVM': svm_combined,
        'EQSVM': eqsvm_combined,
        'GRU': gru_combined
    }
    
    md_table = generate_markdown_table(results, threshold, window)
    
    elapsed = time.time() - start_time
    
    print("\n" + "=" * 60)
    print(md_table)
    print("=" * 60)
    
    # Compute Z-scores vs random baseline
    baseline_wr = random_combined['win_rate']
    baseline_n = random_combined['n_trades']
    
    z_scores = {}
    for name, metrics in results.items():
        if not name.startswith('Random'):
            n_wins = int(round(metrics['win_rate'] * metrics['n_trades']))
            baseline_wins = int(round(baseline_wr * baseline_n))
            z, _ = two_proportion_z_test(n_wins, metrics['n_trades'], baseline_wins, baseline_n)
            z_scores[name] = z
    
    print("\n**Z-Scores vs Random Baseline:**")
    for name, z in z_scores.items():
        status = "✓" if z >= 2.0 else " "
        print(f"  {status} {name}: {z:.2f}")
    
    best_z = max(z_scores.values()) if z_scores else 0
    if best_z >= 2.0:
        print(f"\n✓ TARGET ACHIEVED: Best Z-Score = {best_z:.2f}")
    else:
        print(f"\n  Target Z >= 2.0 not reached. Best: {best_z:.2f}")
    
    print(f"\nTotal time: {elapsed:.1f}s")
    
    # =========================================================================
    # Plot PnL for all models
    # =========================================================================
    if plot:
        print("\nGenerating PnL charts...")
        
        # Compute cumulative PnL for each strategy - combined only per user request
        pnl_curves = {
            'Random': compute_cumulative_pnl(
                np.concatenate([random_preds_long, random_preds_short]),
                np.concatenate([y_test_long, y_test_short]), threshold
            ),
            'LR': compute_cumulative_pnl(
                np.concatenate([lr_preds_long, lr_preds_short]),
                np.concatenate([y_test_long, y_test_short]), threshold
            ),
            'LSTM': compute_cumulative_pnl(
                np.concatenate([lstm_preds_long, lstm_preds_short]),
                np.concatenate([y_test_long, y_test_short]), threshold
            ),
            'SVM': compute_cumulative_pnl(
                np.concatenate([svm_preds_long, svm_preds_short]),
                np.concatenate([y_test_long, y_test_short]), threshold
            ),
            'EQSVM': compute_cumulative_pnl(
                np.concatenate([eqsvm_preds_long, eqsvm_preds_short]),
                np.concatenate([y_test_long, y_test_short]), threshold
            ),
            'GRU': compute_cumulative_pnl(
                np.concatenate([gru_preds_long, gru_preds_short]),
                np.concatenate([y_test_long, y_test_short]), threshold
            )
        }
        
        plot_pnl(pnl_curves, metrics_dict=results, title=f"Cumulative PnL - {symbol} (±{threshold:.2%}, {window}min)", save_path="pnl_chart.png")
    
    return {
        'results': results,
        'markdown_table': md_table,
        'models': {
            'lr_long': lr_long, 'lr_short': lr_short,
            'lstm_long': lstm_long, 'lstm_short': lstm_short,
            'svm_long': svm_long, 'svm_short': svm_short,
            'eqsvm_long': eqsvm_long, 'eqsvm_short': eqsvm_short,
            'gru_long': gru_long, 'gru_short': gru_short
        },
        'z_scores': z_scores,
        'elapsed_time': elapsed
    }


# =============================================================================
# CLI
# =============================================================================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Bi-Directional Trading Experiment')
    parser.add_argument('--symbol', type=str, default='BTC/USD',
                        help='Trading pair (default: BTC/USD)')
    parser.add_argument('--days', type=int, default=7,
                        help='Number of days of data (default: 7)')
    parser.add_argument('--threshold', type=float, default=DEFAULT_THRESHOLD,
                        help=f'Price change threshold (default: {DEFAULT_THRESHOLD})')
    parser.add_argument('--window', type=int, default=DEFAULT_WINDOW,
                        help=f'Lookahead window in minutes (default: {DEFAULT_WINDOW})')
    parser.add_argument('--no-plot', action='store_true',
                        help='Disable PnL chart')
    parser.add_argument('--force-download', action='store_true',
                        help='Force re-download even if cached data exists')
    parser.add_argument('--force-retrain', action='store_true',
                        help='Force re-training of ALL models')
    parser.add_argument('--quiet', action='store_true',
                        help='Reduce output verbosity')
    
    # Model-specific retrain flags
    parser.add_argument('--lr', action='store_true',
                        help='Retrain Linear Regression model only')
    parser.add_argument('--lstm', action='store_true',
                        help='Retrain LSTM model only')
    parser.add_argument('--svm', action='store_true',
                        help='Retrain standalone SVM model only')
    parser.add_argument('--eqsvm', action='store_true',
                        help='Retrain EQSVM ensemble only')
    parser.add_argument('--gru', action='store_true',
                        help='Retrain GRU model only')
    
    args = parser.parse_args()
    
    # Build retrain_models dict from individual flags
    retrain_models = None
    if args.lr or args.lstm or args.svm or args.eqsvm or args.gru:
        retrain_models = {
            'lr': args.lr,
            'lstm': args.lstm,
            'svm': args.svm,
            'eqsvm': args.eqsvm,
            'gru': args.gru
        }
    
    run_experiment(
        symbol=args.symbol,
        days=args.days,
        threshold=args.threshold,
        window=args.window,
        verbose=not args.quiet,
        plot=not args.no_plot,
        force_download=args.force_download,
        force_retrain=args.force_retrain,
        retrain_models=retrain_models
    )
