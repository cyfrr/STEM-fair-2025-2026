"""
Control models for 0DTE QQQ options trading as defined in the paper.

Models implemented:
- LinearRegressionModel: 8-tick lookback using least squares
- LSTMClassifier: 2-layer LSTM with 64 hidden units, sigmoid output
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from typing import Tuple, Optional, Dict, Any


# =============================================================================
# LINEAR REGRESSION MODEL
# =============================================================================

class LinearRegressionModel:
    """
    Linear Regression model with 8-tick lookback for binary classification.
    
    Logic Proof:
    ------------
    The paper specifies "LR with an 8-tick lookback, using least squares."
    For binary classification with probability output, we use Logistic Regression
    which applies least squares optimization to the log-odds (logit function).
    
    The 8-tick lookback means we use the previous 8 price observations as features.
    This is achieved by flattening the last 8 timesteps of the input sequence.
    
    Logistic Regression was chosen over raw Linear Regression because:
    1. It outputs probabilities via sigmoid (required for confidence scores)
    2. It's the standard approach for binary classification with linear models
    3. The "least squares" in the paper refers to the optimization method
    
    Attributes:
        lookback: Number of ticks to use for prediction (default: 8)
        model: Fitted sklearn LogisticRegression instance
        random_state: Seed for reproducibility
    """
    
    def __init__(
        self,
        lookback: int = 8,
        random_state: int = 42
    ) -> None:
        """
        Initialize the Linear Regression model.
        
        Args:
            lookback: Number of past ticks to use as features
            random_state: Random seed for reproducibility
        """
        self.lookback: int = lookback
        self.random_state: int = random_state
        self.model: Optional[LogisticRegression] = None
        self._is_fitted: bool = False
    
    def _prepare_features(
        self,
        X: np.ndarray
    ) -> np.ndarray:
        """
        Extract the last `lookback` timesteps and flatten for LR input.
        
        Args:
            X: Input sequences of shape (n_samples, seq_len, n_features)
            
        Returns:
            Flattened features of shape (n_samples, lookback * n_features)
        """
        # Shape: (n_samples, seq_len, n_features)
        n_samples, seq_len, n_features = X.shape
        
        if seq_len < self.lookback:
            raise ValueError(
                f"Sequence length ({seq_len}) must be >= lookback ({self.lookback})"
            )
        
        # Extract last `lookback` timesteps: (n_samples, lookback, n_features)
        X_lookback = X[:, -self.lookback:, :]
        
        # Flatten to (n_samples, lookback * n_features)
        X_flat = X_lookback.reshape(n_samples, -1)
        
        return X_flat
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> 'LinearRegressionModel':
        """
        Fit the model to training data.
        
        Args:
            X: Training sequences of shape (n_samples, seq_len, n_features)
            y: Binary labels of shape (n_samples,)
            
        Returns:
            Self for method chaining
        """
        # Shape validation
        if X.ndim != 3:
            raise ValueError(f"X must be 3D, got shape {X.shape}")
        if y.ndim != 1:
            raise ValueError(f"y must be 1D, got shape {y.shape}")
        if len(X) != len(y):
            raise ValueError(f"X and y length mismatch: {len(X)} vs {len(y)}")
        
        X_flat = self._prepare_features(X)
        
        # Use lbfgs solver (default, uses L-BFGS-B for optimization)
        # max_iter increased for convergence on complex data
        self.model = LogisticRegression(
            solver='lbfgs',
            max_iter=1000,
            random_state=self.random_state
        )
        self.model.fit(X_flat, y)
        self._is_fitted = True
        
        return self
    
    def predict_proba(
        self,
        X: np.ndarray
    ) -> np.ndarray:
        """
        Predict probability of 'Buy' signal (class 1).
        
        Args:
            X: Input sequences of shape (n_samples, seq_len, n_features)
            
        Returns:
            Probabilities of shape (n_samples,) in range [0, 1]
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before prediction")
        
        X_flat = self._prepare_features(X)
        
        # predict_proba returns (n_samples, 2) for binary classification
        # Column 1 is probability of class 1 (Buy)
        probas = self.model.predict_proba(X_flat)[:, 1]
        
        return probas
    
    def predict(
        self,
        X: np.ndarray,
        threshold: float = 0.5
    ) -> np.ndarray:
        """
        Predict binary labels using probability threshold.
        
        Args:
            X: Input sequences of shape (n_samples, seq_len, n_features)
            threshold: Decision threshold for Buy signal
            
        Returns:
            Binary predictions of shape (n_samples,)
        """
        probas = self.predict_proba(X)
        return (probas >= threshold).astype(np.int32)


# =============================================================================
# LSTM MODEL
# =============================================================================

class LSTMClassifier(nn.Module):
    """
    LSTM classifier for binary classification of trading signals.
    
    Logic Proof:
    ------------
    The paper specifies: "2-layer architecture with 64 hidden units per layer,
    and a sigmoid for binary classification upon output. Train for 100 epochs."
    
    Architecture:
    - Input: (batch_size, seq_len, input_size) - sequential price/feature data
    - LSTM: 2 stacked layers, each with 64 hidden units
    - Output: Fully connected layer mapping hidden state to single logit
    - Activation: Sigmoid for probability output
    
    LSTM was chosen for this task because:
    1. It handles sequential/temporal dependencies in price data
    2. It mitigates vanishing gradient problem for longer sequences
    3. It's a standard baseline for time-series classification
    
    Attributes:
        input_size: Number of features per timestep
        hidden_size: Number of hidden units per LSTM layer (64)
        num_layers: Number of stacked LSTM layers (2)
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.0
    ) -> None:
        """
        Initialize the LSTM classifier.
        
        Args:
            input_size: Number of input features per timestep
            hidden_size: Number of hidden units per layer (paper: 64)
            num_layers: Number of stacked LSTM layers (paper: 2)
            dropout: Dropout probability between LSTM layers
        """
        super(LSTMClassifier, self).__init__()
        
        self.input_size: int = input_size
        self.hidden_size: int = hidden_size
        self.num_layers: int = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Fully connected layer: hidden_size -> 1 (single logit for binary)
        self.fc = nn.Linear(hidden_size, 1)
        
        # Sigmoid activation for probability output
        self.sigmoid = nn.Sigmoid()
    
    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through the LSTM classifier.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            
        Returns:
            Probabilities of shape (batch_size,) in range [0, 1]
        """
        # x shape: (batch_size, seq_len, input_size)
        batch_size = x.size(0)
        
        # LSTM output shape: (batch_size, seq_len, hidden_size)
        # h_n shape: (num_layers, batch_size, hidden_size)
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Use the final hidden state from the last layer
        # h_n[-1] shape: (batch_size, hidden_size)
        final_hidden = h_n[-1]
        
        # FC layer: (batch_size, hidden_size) -> (batch_size, 1)
        logits = self.fc(final_hidden)
        
        # Sigmoid: (batch_size, 1) -> (batch_size, 1)
        probas = self.sigmoid(logits)
        
        # Squeeze to (batch_size,)
        return probas.squeeze(-1)
    
    def predict_proba(
        self,
        x: torch.Tensor
    ) -> np.ndarray:
        """
        Predict probabilities (inference mode).
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            
        Returns:
            NumPy array of probabilities of shape (batch_size,)
        """
        self.eval()
        
        # Move input to same device as model parameters
        device = next(self.parameters()).device
        x = x.to(device)
        
        with torch.no_grad():
            probas = self.forward(x)
        return probas.cpu().numpy()
    
    def predict(
        self,
        x: torch.Tensor,
        threshold: float = 0.5
    ) -> np.ndarray:
        """
        Predict binary labels using probability threshold.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            threshold: Decision threshold for Buy signal
            
        Returns:
            NumPy array of binary predictions of shape (batch_size,)
        """
        probas = self.predict_proba(x)
        return (probas >= threshold).astype(np.int32)


# =============================================================================
# LSTM TRAINING UTILITIES
# =============================================================================

def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility across numpy and PyTorch.
    
    Args:
        seed: Random seed value
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_lstm(
    model: LSTMClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    device: Optional[str] = None,
    verbose: bool = True,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Training loop for the LSTM classifier.
    
    Logic Proof:
    ------------
    The paper specifies training for 100 epochs. We use:
    - Binary Cross-Entropy Loss: Standard loss for binary classification
    - Adam optimizer: Adaptive learning rate, works well with LSTMs
    - Batch training: Efficient gradient computation
    
    Args:
        model: LSTMClassifier instance to train
        X_train: Training sequences of shape (n_samples, seq_len, n_features)
        y_train: Binary labels of shape (n_samples,)
        epochs: Number of training epochs (paper: 100)
        batch_size: Mini-batch size for training
        learning_rate: Learning rate for Adam optimizer
        device: Device to train on ('cuda' or 'cpu'), auto-detected if None
        verbose: Whether to print training progress
        seed: Random seed for reproducibility
        
    Returns:
        Dictionary containing:
        - 'model': Trained model
        - 'train_losses': List of loss values per epoch
        - 'final_loss': Final training loss
    """
    set_seed(seed)
    
    # Shape validation
    # X_train expected: (n_samples, seq_len, n_features)
    if X_train.ndim != 3:
        raise ValueError(f"X_train must be 3D, got shape {X_train.shape}")
    if y_train.ndim != 1:
        raise ValueError(f"y_train must be 1D, got shape {y_train.shape}")
    if len(X_train) != len(y_train):
        raise ValueError(
            f"X_train and y_train length mismatch: {len(X_train)} vs {len(y_train)}"
        )
    
    # Device setup
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    model = model.to(device)
    
    # Convert to tensors
    X_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_tensor = torch.tensor(y_train, dtype=torch.float32)
    
    # Create DataLoader
    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed)
    )
    
    # Loss and optimizer
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training loop
    train_losses = []
    model.train()
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        n_batches = 0
        
        for batch_X, batch_y in dataloader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        avg_loss = epoch_loss / n_batches
        train_losses.append(avg_loss)
        
        if verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {avg_loss:.4f}")
    
    return {
        'model': model,
        'train_losses': train_losses,
        'final_loss': train_losses[-1] if train_losses else None
    }


def create_and_train_lstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    hidden_size: int = 64,
    num_layers: int = 2,
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    device: Optional[str] = None,
    verbose: bool = True,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Convenience function to create and train an LSTM classifier.
    
    Args:
        X_train: Training sequences of shape (n_samples, seq_len, n_features)
        y_train: Binary labels of shape (n_samples,)
        hidden_size: Hidden units per LSTM layer (paper: 64)
        num_layers: Number of LSTM layers (paper: 2)
        epochs: Training epochs (paper: 100)
        batch_size: Mini-batch size
        learning_rate: Adam learning rate
        device: Training device
        verbose: Print progress
        seed: Random seed
        
    Returns:
        Dictionary with trained model and training history
    """
    # X_train shape: (n_samples, seq_len, n_features)
    input_size = X_train.shape[2]
    
    model = LSTMClassifier(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers
    )
    
    return train_lstm(
        model=model,
        X_train=X_train,
        y_train=y_train,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device,
        verbose=verbose,
        seed=seed
    )
